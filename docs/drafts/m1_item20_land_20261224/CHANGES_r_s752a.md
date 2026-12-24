# Changes in s752a, against `READY_i20_s743a.md` (documents only)

No line of the package changed. `package_i20_land.diff` is byte-identical to s743a's `package_i20_s743a.diff` (`cmp`). Every change below is in the READY or in the to-do text.

## 1. The READY: places other than the limits

| Place | Old (s743a) | New (s752a) | Why |
|---|---|---|---|
| Prior record | s743a's searches at `b7c5e93` | s752a's searches at `c7f34e3` added; s743a's and s748a's cited as standing; labels for B1, B2, G1, G2, the NITs | brief point 1 |
| Base | `b7c5e937406c26d4aa9eed63fa8958b56e7a4204` | `c7f34e3ba1830764c59b691a24e822f14e24f060`, with the package's build base named apart | the base true on this HEAD |
| Proof and scratch folders | `/tmp/s743a_LSa3` on the Kamrui, removed | none kept by s752a; the earlier ones named as removed by their jobs | |
| Status | "ready for its attack" | "ready for the landing proof"; the three VM101 files still owed | the attack is done (s748a) |
| History line | ends "reviewed by Beta" | adds s743a, s748a, s752a | |
| What the last attack found | none | new paragraph: no single storage error resets the streak; B1, B2 on main, outside the package; fix rounds used up | s748a summary |
| Tests | s743a's runs | the same, with s748a's repeat (89 of 89, 10 of 10) and its own nine planted faults (5 caught, 4 green); "s752a ran no test" | s748a section 6 |
| What an ordinary run shows | "As in the s729a READY" | cites s748a section 4 (12 comparisons) | |
| At landing | ends with "Hashes: `LANDING_HASHES.txt`" | hashes moved to `landing_paths.txt` and `s743a/LANDING_HASHES.txt` | landing set |
| Line places | none | new short section: `HEAD:` and `pkg:` | brief: line numbers true on HEAD |
| Attack findings | none | new table: G3, N1, N2, N3, N4 as s748a wrote them. **N3 was not named in the brief**; it is added so that every s748a finding is in the record. The lead may drop it | brief point 1 |
| For the owner | two bullets | the path of `READY_i20_s729a.md` named (in the review clone on VM101, not in the repository); Question 9 bullet extended by L13; a new bullet: whether to fix B1 and B2 now | s748a "B1 and B2 need a to-do row… whether to fix them now is the owner's choice" |
| Record paths in L1 | `outputs/daemon_read_fault.txt` | `s743a/outputs/daemon_read_fault.txt` | the folder it lands in |
| L10 | "the "K2 paths" row (`docs/TODO_CONSOLIDATED.md:187`)" | "(HEAD: `docs/TODO_CONSOLIDATED.md:187`; `:190` after this landing's to-do edit)" | the to-do edit adds three lines above it |

## 2. The limits: old and new texts

### L13

**Old:** After a failed folder sync or a failed archive copy the run ends in an error but is already counted, so a legacy rerun counts the draw twice. The warning applies to both; the program prints it only for the folder sync

**New:** **After any of these fails, the run ends in an error but this draw's miss is already counted in the saved file, so a legacy rerun counts the draw twice (a streak of 4 goes to 6):** the folder sync after the rename (pkg: `chapter_13_diagnostics.py:601-611`); the archive copy (pkg: `:1424-1427`; run by s748a); closing the lock file (pkg: `:580`); writing `pending_approval.json` (pkg: `chapter_13_triggers.py:514`, `:633`); appending to `chapter13_cycle_history.jsonl` (pkg: `chapter_13_orchestrator.py:655-658`, called at `:540`, `:554`, `:649`). **In the daemon, a failed cycle-history write or a failed flag removal (pkg: `chapter_13_orchestrator.py:346`) repeats the draw by itself, with no one rerunning it: the flag stays and the next poll processes the same draw again (4 to 6, s748a `outputs/daemon.txt`).** The program warns about the double count only for the folder sync; after the others the daemon logs "Daemon error" and says nothing about counting. Measured by s748a: of 170 single failed storage calls in a standalone run, 12 counted and then failed (3 with the warning, 9 without); of 132 in `--once`, 21 (3 with, 18 without). Main has the same, for the archive by a run and for the rest by reading (s748a G2)

**Why:** s748a G2 and section 2. The line places are s752a's, read in the package tree on `c7f34e3`. Which of the 12 and 21 calls are which place, s748a's report does not say; the counts are its totals.

### L18

**Old:** B161's write-back of the sealed grade runs just after the lock is released. All of this needs `--sealed-write-back on`; the default is off. A run that stops between grading and write-back leaves the grade counted but never credited (row B213). This package adds: **(a)** a previous file main would write over: `null`, `[]`, `0`, `false`, `""`, or some wrong types inside an object. **(b)** with a healthy file, a failed sync, rename or folder sync, and now also a failed lookup after the grade is written. **(c)** a refused run, with a healthy file. It writes no grade. What the retry credits depends on the draws in the dataset version it grades, not on when a draw arrived. If that version holds a newer due draw, one run can grade both but credits only the latest

**New:** **The triggers part needs no switch.** On the sealed route the grade is written under the lock before the previous file is read. If a look at the previous file fails there, the run stops with an error after the grade is written. The retry finds that grade already counted (`no_counted_grade`) and **never evaluates the triggers for that draw, with `--sealed-write-back` off as well as on** (s748a G1, `s748a/outputs/sealed_route.txt`; the skip rule itself is Beta X-M1-ITEM21 R1). The sealed streak stays right, because it comes from the grade file. Main has the same loss when the loader's second look fails; main went through, and evaluated the triggers, when the reader's own look failed. Table below. **The credit part needs `--sealed-write-back on`** (default off). B161's write-back of the sealed grade runs just after the lock is released. A run that stops between grading and write-back leaves the grade counted but never credited (row B213). This package adds: **(a)** … **(b)** with a healthy file, a failed sync, rename or folder sync, and also a failed lookup after the grade is written. **(c)** … (the rest as before)

Plus a new table under the limits, s748a's sealed-route table, word for word, with one line added: "With the switch off the credit column does not apply; the triggers column is the same."

**Why:** s748a G1: "L18 says all of its points need the switch on; that is wrong for the triggers." The old sentence "All of this needs `--sealed-write-back on`" is removed. "and now also" in (b) becomes "and also".

### L19

**Old:** `run_soak_c.sh:306-313` deletes every `*.lock` file older than 60 minutes without asking whether a run holds it. If it does so while a Chapter 13 run is active, a second run can start beside the first and one miss is lost (Beta reproduced it without running the script). Do not start that script during a Chapter 13 run

**New:** the same, with after "holds it": "(`:310-313`; line `:306` also removes `pending_approval.json` and `new_draw.flag`)", and at the end: "Stated; no work now (to-do line)".

**Why:** brief point 2 (the to-do line for `run_soak_c.sh:306-313`). Read on `c7f34e3`: lines 310-313 find and delete the old lock files; line 306 is `rm -f pending_approval.json new_draw.flag`, which is inside the cited range. No work is proposed.

### L21 (new)

**Old:** none.

**New:** see the READY, L21. In short: **B1**, one failed look at the draw flag (`_clear_new_draw_flag`, HEAD `chapter_13_orchestrator.py:343`, pkg `:345`) makes the daemon count one draw twice: the streak went from 4 to 6, both cycles reported success, the log showed no error. **B2**, one failed look at the prediction pool (`load_json_safe`, HEAD `chapter_13_diagnostics.py:96`, pkg `:100`, through `load_predictions`, HEAD `:151`, pkg `:155`) saves a hit as a miss: a hit run saved 5 in place of 0, exit 0, no error. Both on main today, outside this package. With the list of the same pattern from `CHANGES_s743a.md` part 3.

**Why:** s748a B1, B2 and "New limit: B1 and B2". The words "count one draw twice" and "saves a hit as a miss" are the attacker's; nothing is softened. The last sentence of L21 (only the two test/manual tools raise the flag, `docs/CHAPTER_13_AUDIT.md:366`) states where the flag comes from today; it does not narrow B1.

## 3. The to-do text

See `todo_rows_s752a.md` (old and new rows) and `todo_edit.diff`.
