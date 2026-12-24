## Prior record

**1. Searches run.** At `b7c5e93` by s743a (its READY, `s743a/READY_i20_s743a.md`, "Prior record"), and at `7495239` by s748a (`s748a/ATTACK_s748a.md`, "Prior record"). Those stand. This revision, at `c7f34e3`, from the worktree root, `/bin/grep -rlE <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`docs/TB_RULING_*` also matches the requests):

| Term | Files |
|---|---|
| `_clear_new_draw_flag` | 0 |
| `new_draw\.flag` | 9 |
| `load_json_safe` | 0 |
| `previous_diagnostics` | 10 |
| `run_soak_c` | 6 |
| `ITEM20\|item 20` | 5 |
| `counted twice\|count(s)? (it\|one draw) twice` | 2 (B133 and Step 1 resume requests; other subjects) |

Read in context: `docs/TODO_CONSOLIDATED.md:184` (the open row), `:495` (B213); `docs/CHAPTER_13_AUDIT.md:366`, `:410`, `:412`; `docs/exchange/from_beta/X-M1-ITEM21_R1_BETA_REVIEW.md:96`; Beta's review X-M1-ITEM20 R1, now on main at `docs/exchange/from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md` (byte-identical to the input copy).

**2. What already decides or records this**

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md:184` | the open row: temporary file and rename, under a lock |
| `docs/TODO_CONSOLIDATED.md:495` (B213) | a counted grade whose cycle fails before the write-back is never credited |
| `docs/exchange/from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md` | Beta R1: one LIVE objection (Q1), fixed by s743a; corrections to limits |
| `docs/CHAPTER_13_AUDIT.md:366`, `:410` | only the two test/manual tools raise `new_draw.flag` on the host |
| `docs/CHAPTER_13_AUDIT.md:412` | names `run_soak_c.sh:306` as cleanup |
| `s743a/CHANGES_s743a.md` part 3 (input, lands with this set) | the same `exists()` pattern on the flag, the halt files and the other inputs, by reading |
| `s748a/ATTACK_s748a.md` (input, lands with this set) | B1, B2, G1, G2, G3, N1 to N4 |

**3. Labels**

| Item | Label |
|---|---|
| L13 widened by G2 | the folder sync and archive copy ALREADY RECORDED (L13); the rest NEW (s748a G2) |
| L18 corrected by G1 | the skip rule ALREADY RECORDED (Beta X-M1-ITEM21 R1); this way into it, without the switch, NEW (s748a G1) |
| L21, B1: one failed look at the flag counts one draw twice | the `exists()` pattern ALREADY RECORDED (`CHANGES_s743a.md` part 3); the double count NEW (s748a B1) |
| L21, B2: one failed look at the pool saves a hit as a miss | ALREADY RECORDED by reading (`CHANGES_s743a.md` part 3); the run NEW (s748a B2) |
| L19, `run_soak_c.sh:306-313` | ALREADY RECORDED (Beta R1 Q7; this READY L19) |
| N1, N2, G3, N3, N4 | NEW (s748a) |
| Changes a ruling | nothing |

**4. Not searched:** `logs/` (owner rulings), the hosts, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, and the earlier records of this item (`build/`, `attack1/`, `fixattack/`, `refit/`), which are in the review clone on VM101 and not in this repository.

# READY: M1 item 20, landing revision (s752a, documents only)

Base: c7f34e3ba1830764c59b691a24e822f14e24f060
Package built on: b7c5e937406c26d4aa9eed63fa8958b56e7a4204 (s743a). Between the two only six files under `docs/exchange/` changed; no path of the package. The package applies on `c7f34e3` unchanged, and the five files it gives match `s743a/LANDING_HASHES.txt`.
Proof and scratch folders: none kept by s752a (one temporary folder under `/tmp`, removed). s743a's `/tmp/s743a_LSa3` and s748a's `/tmp/s748a`, `/tmp/s748a_b` were removed by those jobs.
Status: ready for the landing proof. Not landed. **The three VM101 test files below are still owed.** No line of the package changed in this revision; only this record and the to-do text.

Built by s670a, fixed by s686a (round 1), attacked by s675a and l007a, refitted by s729a, checked by s735a, reviewed by Beta (R1), fixed by s743a (round 2 of 2), attacked by s748a, records corrected by s752a. No new setting, switch, lock or file beyond what s743a listed. No hit rate was measured.

**What the last attack found** (s748a): **no single storage error resets the saved streak any more.** Two faults found then (B1, B2) are on main today too and lie outside the changed lines; they are stated as L21 and get a to-do row of their own. The fix rounds for this item are used up; whether to fix B1 and B2 now is the owner's choice.

## Beta's case, before and after

Unchanged from s743a. Five ordinary misses give a streak of 4. The sixth run meets one storage error while looking the file up.

| | Before (s729a) | Now |
|---|---|---|
| Standalone program | exit 0, saves 0 | exit 99, file unchanged |
| `--once` | reports success, saves 0 | `outcome: error` (exit still 0), file unchanged |
| Ordinary retry | counts from 0 | gives 5, with the miss-limit flag |

## Tests

From s743a, on `b7c5e93`; repeated by s748a on `7495239`. s752a ran no test (documents only). The base moved by `docs/exchange/` files only.

| Run | Result |
|---|---|
| `tests/test_chapter13_previous_result.py` with this package | 89 passed (s743a), 89 of 89 (s748a) |
| `tests/test_c13_audit_result_g.py` | 10 passed (s743a), 10 of 10 (s748a) |
| The 17 new cases on the s729a code | 12 failed, 5 passed |
| Planted faults | s743a: 9 of 9 caught. s748a's own nine: 5 caught, 4 stay green (G3, N3) |

**Not run.**
- **Owed on VM101:** `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, and alone `tests/test_hash_fields_b7_b9_b10_b11.py`. The real loop around the changed Chapter 13 has still not run. Beta adds: check there that the comparisons were really reached on both sides.
- The other test files that import or name a changed path: the landing proof (`PROOF_LIST_i20.md`).

## What an ordinary run shows

A good run saves the same bytes (s748a section 4: 12 comparisons, exit code, output text, every file and the permission bits the same). Only runs where a lookup of the previous file fails change, and a dry run on a dangling link (now stops, exit 99).

**At landing:** restart any running Chapter 13 daemon; the old code takes no lock. `.gitignore` keeps the seven lines item 10 added.

## Line places

Lines named `HEAD:` are on `c7f34e3` (main today, without the package). Lines named `pkg:` are in the tree after landing. `chapter_13_orchestrator.py` moves by 2 lines up to the daemon loop.

## Limits

Changed or new in this revision: **L13, L18, L19, L21**. Old and new texts: `CHANGES_r_s752a.md`. L1 to L12, L14 to L17 and L20 are s743a's, word for word, except that record paths now start with the folder they land in (`s743a/`, `s748a/`) and L10 names where its to-do row moves.

| # | Limit |
|---|---|
| L1 | A previous file that cannot be used still costs the daemon its draw: the cycle starts, fails and clears the flag. For bad JSON this is today's rule. For `null`, `[]`, `0`, `false`, `""`, and some wrong types of hit survivors or top features, it is new. **Also new: one storage error on the lookup or read inside the cycle, with a healthy file.** Main processed that draw but reset the count (`s743a/outputs/daemon_read_fault.txt`). An error on the earlier check, before the cycle, costs nothing: the draw waits. With B161's switch on, a lost draw's credit is lost too (L18) |
| L2 | A flag raised for another draw while a daemon cycle runs is cleared with the first, as today |
| L3 | Top features is an object. A wrong value inside it, or an unusable member of the hit-survivors list, can still stop the run with a general error. The number checks also accept true and false |
| L4 | Power loss was not tested, only the order of the syncs and the rename |
| L5 | The current output and the archive copy are still written in place |
| L6 | The lock covers the two programs that save, on one machine; not claimed for a network folder |
| L7 | A hard kill can leave a temporary file. Git and every run ignore it; nothing removes it |
| L8 | A child process forked while the lock is held keeps it. No fork was found in the code searched |
| L9 | Just after a run takes the lock, a refusal can name the previous holder |
| L10 | Overlaps: B195 edits `chapter_13_diagnostics.py`; B206 and the "K2 paths" row (HEAD: `docs/TODO_CONSOLIDATED.md:187`; `:190` after this landing's to-do edit) touch the same programs |
| L11 | **One refused poll is enough to lose a draw.** The flag does not say which draw, and a cycle reads only the latest. If draw A's poll is refused, A is lost if B becomes the latest before the next successful read. The two need not both arrive while the lock is held: Beta lost A with B published 20 ms after the release. On the sealed route no grade is lost while both records stay eligible and available, but A's credit is (L18) |
| L12 | A run by hand and the daemon can both count one draw, as today when they run in turn |
| L13 | **After any of these fails, the run ends in an error but this draw's miss is already counted in the saved file, so a legacy rerun counts the draw twice (a streak of 4 goes to 6):** the folder sync after the rename (pkg: `chapter_13_diagnostics.py:601-611`); the archive copy (pkg: `:1424-1427`; run by s748a); closing the lock file (pkg: `:580`); writing `pending_approval.json` (pkg: `chapter_13_triggers.py:514`, `:633`); appending to `chapter13_cycle_history.jsonl` (pkg: `chapter_13_orchestrator.py:655-658`, called at `:540`, `:554`, `:649`). **In the daemon, a failed cycle-history write or a failed flag removal (pkg: `chapter_13_orchestrator.py:346`) repeats the draw by itself, with no one rerunning it: the flag stays and the next poll processes the same draw again (4 to 6, s748a `outputs/daemon.txt`).** The program warns about the double count only for the folder sync; after the others the daemon logs "Daemon error" and says nothing about counting. Measured by s748a: of 170 single failed storage calls in a standalone run, 12 counted and then failed (3 with the warning, 9 without); of 132 in `--once`, 21 (3 with, 18 without). Main has the same, for the archive by a run and for the rest by reading (s748a G2) |
| L14 | Exit codes. Standalone: a refused run and bad content both exit 2; a lock file that cannot be opened, or a failed lookup or read, exits 99. An ordinary `--once` whose cycle failed exits 0 and says `outcome: error` |
| L15 | The three VM101 files above |
| L16 | While the package is uncommitted, gate 22 of `tests/test_s172_phase4_coordinator.py` and `W-NO-WEAKENING` of `tests/test_gate12_cleantree_admission.py` are red, because they compare the working tree with HEAD. That they clear on a clean landing is an inference from reading; nobody has run it |
| L17 | A daemon already running at landing keeps the old code until it is restarted |
| L18 | **The triggers part needs no switch.** On the sealed route the grade is written under the lock before the previous file is read. If a look at the previous file fails there, the run stops with an error after the grade is written. The retry finds that grade already counted (`no_counted_grade`) and **never evaluates the triggers for that draw, with `--sealed-write-back` off as well as on** (s748a G1, `s748a/outputs/sealed_route.txt`; the skip rule itself is Beta X-M1-ITEM21 R1). The sealed streak stays right, because it comes from the grade file. Main has the same loss when the loader's second look fails; main went through, and evaluated the triggers, when the reader's own look failed. Table below. **The credit part needs `--sealed-write-back on`** (default off). B161's write-back of the sealed grade runs just after the lock is released. A run that stops between grading and write-back leaves the grade counted but never credited (row B213). This package adds: **(a)** a previous file main would write over: `null`, `[]`, `0`, `false`, `""`, or some wrong types inside an object. **(b)** with a healthy file, a failed sync, rename or folder sync, and also a failed lookup after the grade is written. **(c)** a refused run, with a healthy file. It writes no grade. What the retry credits depends on the draws in the dataset version it grades, not on when a draw arrived. If that version holds a newer due draw, one run can grade both but credits only the latest |
| L19 | `run_soak_c.sh:306-313` deletes every `*.lock` file older than 60 minutes without asking whether a run holds it (`:310-313`; line `:306` also removes `pending_approval.json` and `new_draw.flag`). If it does so while a Chapter 13 run is active, a second run can start beside the first and one miss is lost (Beta reproduced it without running the script). Do not start that script during a Chapter 13 run. Stated; no work now (to-do line) |
| L20 | If somebody hard-links the lock's name to another file, the program writes its holder line into that file. Linked to the previous file, it destroys it, although the message says it was left as it is (Beta reproduced it). No program here makes such a link. A symbolic link is refused |
| L21 | **Two faults on main today, outside this package, not fixed by it (s748a B1, B2; to-do row of their own).** **B1: one failed look at the draw flag makes the daemon count one draw twice.** After a good daemon cycle, `_clear_new_draw_flag` asks `os.path.exists` (HEAD: `chapter_13_orchestrator.py:343`; pkg: `:345`). One storage error there reads as "no flag", so the flag stays and the next poll processes the same draw again. **One draw moved the streak from 4 to 6, both cycles reported success, and the log showed no error** (s748a `outputs/daemon.txt`). **B2: one failed look at the prediction pool saves a hit as a miss.** `load_predictions` (HEAD: `chapter_13_diagnostics.py:151`; pkg: `:155`) goes through `load_json_safe`, whose `os.path.exists` (HEAD: `:96`; pkg: `:100`) takes one storage error for "no file" and returns an empty pool. **A run that was a hit saved a streak of 5 in place of 0, exit 0, with no error.** A retry gives 0. On main both are the same. The same pattern on other files of the two programs: `s743a/CHANGES_s743a.md` part 3 (the halt files, HEAD: `chapter_13_orchestrator.py:267`, `:272`, `:1410`; the flag check, HEAD: `:323`; the other inputs through `load_json_safe`), by reading, not tested. Today only the two test/manual tools raise the flag on the host (`docs/CHAPTER_13_AUDIT.md:366`) |

### L18, the sealed route (s748a, `s748a/outputs/sealed_route.txt`; made-up seals, one due draw, a miss)

| Failed look | First run | Retry | Triggers | Credit rows, switch on |
|---|---|---|---|---|
| none | grade written, success | not needed | evaluated | 3 |
| before the lock | error, no grade written | grades normally | evaluated on the retry | 3 |
| first look under the lock, or the one inside the loader | error, grade already written | `no_counted_grade` | **never** | **0** |
| main, the reader's own look fails | success | not needed | evaluated | 3 |
| main, the loader's second look fails | error, grade already written | `no_counted_grade` | never | 0 |

With the switch off the credit column does not apply; the triggers column is the same.

## Attack findings stated as they are (s748a)

| # | Finding |
|---|---|
| G3 | The tests try only `EIO` and `EACCES`. With `ESTALE` (a stale network handle) planted as "absent", all 89 tests stay green. The code itself is right |
| N1 | A file found before the lock and gone at the read starts over at 0 with exit 0. No program was found that removes it |
| N2 | After a cycle error the daemon logs "Cycle complete: error". It does not say the flag was cleared, and "then run again" does not say it must be by hand, before the next draw |
| N3 | Three more planted faults stay green: an output hard-linked to the lock, a dangling lock name, and the output compared by `lstat` |
| N4 | Two added lines hold only spaces (`package_i20_land.diff:352`, `:404`; `git apply` warns "2 lines add whitespace errors"). Beta reported them; still there, the package is not changed |

## For the owner

The ten questions in `READY_i20_s729a.md` (in the review clone on VM101, `docs/drafts/m1_item20_beta_r1_20261223/refit/`, lines 144-155; not in this repository) stand. Touched since:

- **Question 9** (keep the flag after a failed daemon cycle?): one storage error now also ends in a failed cycle (L1). L13 adds: a failed flag removal or history write repeats the draw.
- **Question 5** (a missing file) is unchanged: truly absent still starts over.
- **New:** whether to fix B1 and B2 now (L21); the fix rounds of this item are used up.
