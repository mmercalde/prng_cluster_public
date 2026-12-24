## Prior record

**1. Searches run** at `b7c5e93` (s743a): `/bin/grep -rlE` for `previous_diagnostics` (8 files), `new_draw\.flag` (8), `os\.path\.exists|exists\(\)` (18), `run_soak_c` (5), `item 20|ITEM20` (2), `B213` (1)
over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (with the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.
Also `git grep -nE "previous_diagnostics|PREVIOUS_DIAGNOSTICS"` over tracked files outside `docs/` and `tests/`: only `chapter_13_diagnostics.py` uses the file on main. I opened the lines named below, not every file found.

**2. What already decides or records this**

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md:184` | the open row: temporary file and rename, under a lock |
| `docs/TODO_CONSOLIDATED.md:495` (B213) | a counted grade whose cycle fails before the write-back is never credited |
| Beta's review X-M1-ITEM20 R1, 2026-12-24 (input `beta/`; not in the repository at this base) | one LIVE objection, Q1; corrections to six limits; two more from Q7 |
| `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md:53-67` | the same fault, a hidden lookup error, in another reader |
| `READY_i20_s729a.md` and `CHECK_s735a.md` (inputs) | the package before this round, and its earlier records |

**3. Labels**

| Item | Label |
|---|---|
| A failed lookup resets the count (Q1); the corrected limits; the two from Q7 | ALREADY RECORDED (Beta R1) |
| Two more hidden lookups of the same file: before the lock, and before the save | NEW |
| A dry run took a dangling link for a missing file | NEW |
| The daemon loses the draw if the lookup fails inside a cycle (L1) | NEW, a result of this fix |
| The same `exists()` pattern on other files of the two programs (`CHANGES_s743a.md`, part 3) | NEW |
| Changes a ruling | nothing |

**4. Not searched:** `logs/` (owner rulings), the hosts, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole.

# READY: M1 item 20 after Beta R1 (s743a, fix round 2 of 2)

Base: b7c5e937406c26d4aa9eed63fa8958b56e7a4204
Proof and scratch folders: `/tmp/s743a_LSa3` on the Kamrui, removed at the end of this job.
Status: ready for its attack. Not landed. The three VM101 test files below are still owed.
STOPPED-MEMORY: none (highest 91 MB).

**Q1 is fixed. A failed lookup no longer resets the streak.** Only a file that is truly absent starts the count over. Any other lookup error stops the run, the file stays as it is, and the message names it and the repair.

Built by s670a, fixed by s686a (round 1), attacked by s675a and l007a, refitted by s729a, checked by s735a, reviewed by Beta. This round changes `chapter_13_diagnostics.py` and the package's own test file, nothing else (`CHANGES_s743a.md`). No new setting, switch, lock or file. No hit rate was measured.

## Beta's case, before and after

Five ordinary misses give a streak of 4. The sixth run meets one storage error while looking the file up.

| | Before (s729a) | Now |
|---|---|---|
| Standalone program | exit 0, saves 0 | exit 99, file unchanged |
| `--once` | reports success, saves 0 | `outcome: error` (exit still 0), file unchanged |
| Ordinary retry | counts from 0 | gives 5, with the miss-limit flag |

The same for `EIO` and `EACCES`.

## Tests

One file at a time, in `git archive` trees, CPU only. I read both files for paths first: every data path lies in a made-up temporary folder.

| Run | Result |
|---|---|
| `tests/test_chapter13_previous_result.py`, s729a package unchanged on this HEAD | 72 passed |
| the same file with this round's 17 new cases | **89 passed** |
| the 17 new cases on the s729a code | 12 failed, 5 passed |
| `tests/test_c13_audit_result_g.py` | **10 passed** |
| Planted faults, `exists()` put back among them | 9 of 9 caught (`outputs/mutants.txt`) |

The 5 that pass on the old code: absent file (2), a folder in the file's place (2), and a dangling link in a saving run (1).

One new test fails the 1st, 2nd, 3rd ... lookup of a whole run in turn, through both programs. Every run either stopped with the file untouched or saved the right count.

**Not run here.**
- Owed on VM101: `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, and alone `tests/test_hash_fields_b7_b9_b10_b11.py`. **The real loop around the changed Chapter 13 has still not run.** Beta adds: check there that the comparisons were really reached on both sides.
- Left to the landing proof: the other test files that import a changed file, `tests/test_b161_sealed_write_back.py` and `tests/test_grading_link.py` among them.

## What an ordinary run shows

As in the s729a READY: a good run saves the same bytes. This round changes only runs where a lookup of the previous file fails, and a dry run on a dangling link (now stops, exit 99).

**At landing:** restart any running Chapter 13 daemon; the old code takes no lock. `.gitignore` keeps the seven lines item 10 added. Hashes: `LANDING_HASHES.txt`.

## Limits

Changed or new in this round: L1, L3, L11, L13, L14, L16, L18, L19, L20. Old and new texts side by side: `CHANGES_s743a.md`, part 4.

| # | Limit |
|---|---|
| L1 | A previous file that cannot be used still costs the daemon its draw: the cycle starts, fails and clears the flag. For bad JSON this is today's rule. For `null`, `[]`, `0`, `false`, `""`, and some wrong types of hit survivors or top features, it is new. **Also new: one storage error on the lookup or read inside the cycle, with a healthy file.** Main processed that draw but reset the count (`outputs/daemon_read_fault.txt`). An error on the earlier check, before the cycle, costs nothing: the draw waits. With B161's switch on, a lost draw's credit is lost too (L18) |
| L2 | A flag raised for another draw while a daemon cycle runs is cleared with the first, as today |
| L3 | Top features is an object. A wrong value inside it, or an unusable member of the hit-survivors list, can still stop the run with a general error. The number checks also accept true and false |
| L4 | Power loss was not tested, only the order of the syncs and the rename |
| L5 | The current output and the archive copy are still written in place |
| L6 | The lock covers the two programs that save, on one machine; not claimed for a network folder |
| L7 | A hard kill can leave a temporary file. Git and every run ignore it; nothing removes it |
| L8 | A child process forked while the lock is held keeps it. No fork was found in the code searched |
| L9 | Just after a run takes the lock, a refusal can name the previous holder |
| L10 | Overlaps: B195 edits `chapter_13_diagnostics.py`; B206 and the "K2 paths" row (`docs/TODO_CONSOLIDATED.md:187`) touch the same programs |
| L11 | **One refused poll is enough to lose a draw.** The flag does not say which draw, and a cycle reads only the latest. If draw A's poll is refused, A is lost if B becomes the latest before the next successful read. The two need not both arrive while the lock is held: Beta lost A with B published 20 ms after the release. On the sealed route no grade is lost while both records stay eligible and available, but A's credit is (L18) |
| L12 | A run by hand and the daemon can both count one draw, as today when they run in turn |
| L13 | After a failed folder sync or a failed archive copy the run ends in an error but is already counted, so a legacy rerun counts the draw twice. The warning applies to both; the program prints it only for the folder sync |
| L14 | Exit codes. Standalone: a refused run and bad content both exit 2; a lock file that cannot be opened, or a failed lookup or read, exits 99. An ordinary `--once` whose cycle failed exits 0 and says `outcome: error` |
| L15 | The three VM101 files above |
| L16 | While the package is uncommitted, gate 22 of `tests/test_s172_phase4_coordinator.py` and `W-NO-WEAKENING` of `tests/test_gate12_cleantree_admission.py` are red, because they compare the working tree with HEAD. That they clear on a clean landing is an inference from reading; nobody has run it |
| L17 | A daemon already running at landing keeps the old code until it is restarted |
| L18 | B161's write-back of the sealed grade runs just after the lock is released. All of this needs `--sealed-write-back on`; the default is off. A run that stops between grading and write-back leaves the grade counted but never credited (row B213). This package adds: **(a)** a previous file main would write over: `null`, `[]`, `0`, `false`, `""`, or some wrong types inside an object. **(b)** with a healthy file, a failed sync, rename or folder sync, and now also a failed lookup after the grade is written. **(c)** a refused run, with a healthy file. It writes no grade. What the retry credits depends on the draws in the dataset version it grades, not on when a draw arrived. If that version holds a newer due draw, one run can grade both but credits only the latest |
| L19 | `run_soak_c.sh:306-313` deletes every `*.lock` file older than 60 minutes without asking whether a run holds it. If it does so while a Chapter 13 run is active, a second run can start beside the first and one miss is lost (Beta reproduced it without running the script). Do not start that script during a Chapter 13 run |
| L20 | If somebody hard-links the lock's name to another file, the program writes its holder line into that file. Linked to the previous file, it destroys it, although the message says it was left as it is (Beta reproduced it). No program here makes such a link. A symbolic link is refused |

## For the owner

The ten questions in `READY_i20_s729a.md` stand. Two are touched by this round:

- **Question 9** (keep the flag after a failed daemon cycle?): one storage error now also ends in a failed cycle (L1).
- **Question 5** (a missing file) is unchanged: truly absent still starts over.
