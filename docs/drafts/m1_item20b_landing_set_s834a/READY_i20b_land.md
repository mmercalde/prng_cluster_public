## Prior record

**1. Searches run** (s834a, worktree at `e08f9ba`): `grep -rn "ITEM20B"` in `docs/exchange/LEDGER.md` and `docs/TODO_CONSOLIDATED.md`; `grep -rl "B224" docs --include=*.md` (11 files); `grep -n -i clock docs/TODO_CONSOLIDATED.md`; `ls docs/exchange/*/ | grep ITEM20B`; `ls docs/drafts | grep -iE "item20|landing_set"`; `scripts/owner_land.py:60-110`. The wider record search over the rulings, proposals, chapters and audits is s831a's and s832a's (`records/`); I did not repeat it.

**2. What records the subject:** row B224 (`docs/TODO_CONSOLIDATED.md:556`), part a in row B223, Beta X-M1-ITEM20B R1 (`docs/exchange/from_beta/X-M1-ITEM20B_R1_BETA_REVIEW.md`), and the four papers in `records/`.

| Item | Label |
|---|---|
| The package, its tests, limits 1 to 5 | ALREADY RECORDED (`records/READY_i20b_s831a.md`) |
| Limits 6 and 7 | ALREADY RECORDED (`records/READ_i20b_s832a.md`, GAP 1 and GAP 2) |
| Limits 8 to 15 | ALREADY RECORDED (`records/ATTACK_l139a.md`, Beta's review and its request) |
| Behind items 6, 59, 47 and 27 the package applies with offsets only; the to-do edit | NEW |
| Changes a ruling | none |

**3. Not searched:** the hosts, SER8 archives, the private repository, `logs/` with the owner's rulings, `docs/drafts/` as a whole. The older READY of l118a was added by the lead (`records/READY_l118a.md`, limit 16).

# READY to land: M1 item 20 part b (s834a, 2026-12-25)

Base: e08f9ba644ac26539ce91c08cf7dad38e92a5394
Proof and scratch folders: none left (`/var/tmp/s834a.*` is removed).
Status: built by s831a; read by s832a (BREAK 0, GAP 2, ready to land: yes). The landing proof has not run. s834a ran no test.

## What TFM can do now that it could not do before

- **One storage error no longer passes for "no file".** On main, one failed look at the draw flag counted a draw twice, and one at the prediction pool saved a hit as a miss. Now such a look stops or holds the cycle and names the file and the repair.
- **The unattended daemon counts a draw whose pool or other input failed to read once.** The flag stays and the next poll tries the draw again.
- **A failed look at a halt file no longer reads as "no halt".** The daemon waits for the next poll.
- **A running daemon keeps the retrain time it knew,** and it takes a real retrain that WATCHER or another program records, also in the middle of a cycle.

**It has no switch and acts at once.** Restart any running Chapter 13 daemon after the landing; the old process keeps the old code.

## Where it applies

| Tree | Result |
|---|---|
| `e08f9ba` | applies, no offset |
| `e08f9ba` + `before_1_i06`, `before_2_i59`, `before_3_i47`, `before_4_i27` | applies, no conflict and no fuzz |

Behind the four, only item 59 moves lines here: `chapter_13_orchestrator.py` by 13 lines (hunks 6 to 13), `chapter_13_triggers.py` by 18 (hunks 2 to 6), 21 (hunk 7) and 51 (hunk 8). `before_4_i27.diff` itself applies with an offset of 4 lines in `watcher_policies.json`. By reading, item 59 adds nothing to Chapter 13 before the grade, so the retry stays safe. **No test has run on the two together;** the needed-first list closes that.

## Limits

Places are on `e08f9ba` with the package. O = `chapter_13_orchestrator.py`, T = `chapter_13_triggers.py`, D = `chapter_13_diagnostics.py`.

1. A retrain recorded while the clock was ahead hides the next real retrain if that lead is already over when the daemon looks; the advisor took this as a stated limit (2026-12-25, 9:13 AM): one early request, no stop of the learning (T:248-256).
2. While the held time lies in the future, an older copy whose count is not larger is taken for a retrain, and a real retrain is refused if runs by hand have raised its count above the held one (T:253-254).
3. If the next draw arrives before the retry, the older draw is not counted, because a cycle grades only the newest (O:798-803).
4. A lasting read error is tried at every poll, with a log entry and a cycle history line each time, and a draw history that is missing altogether counts as such an error (O:717, O:843).
5. Beta Q5 is not built: the cooldown file is saved in place, not replaced in one step, because that means rewriting the save and eight tests (T:293-305).
6. While the flag stays after a read error, a run by hand counts the draw twice; the log says so. (O:362-384)
7. Legacy route: a draw that waits is graded against the pool that is there at the retry, also one made after the draw. (D:185-210)
8. Beta Q3 is not built: a retrain entered by hand is not taken if only the count is set to 0, the date is written `02/02/2026`, or an offset other than UTC makes the time sort earlier (T:243-246, T:280).
9. A failed save, a damaged file and the whole sealed route still clear the flag and ask for a run by hand (O:717-718, O:843-847).
10. Inputs read with a default (policies, confidence map, survivors) still take a failed look for "no file" (D:141).
11. A retrain that another program records between the daemon's last read and its save is lost; l139a measured under 0.05 ms for this (T:989-1003).
12. Draws whose cooldown save failed are missing from the count if the daemon ends, or if a run `--once` saves, before the next good save (T:293-305).
13. After a disk failure that keeps a counted flag in place, a restart counts that draw again unless the flag is removed first; the log says so (O:856-870).
14. Damage by another program is taken for the daemon's own only if file number, size and time are all the same; WATCHER replaces the file and cannot cause this (T:258-277).
15. A `last_retrain_at` of `0`, `false`, `[]` or `{}` passes the check for a wrong kind, and the log can say "older state" when the file's retrain is the newer one in truth (T:243-246, T:284).
16. The limits 1 to 8, 11, 12 and 15 of the earlier READY (`records/READY_l118a.md`, section 5) still hold as they stand there; among them: a flag seen half-written, followed by one failed clearing, counts its draw twice, as on main, and at its start a program knows only what the cooldown file says.

Nothing here measures hit rate.

## The landing

1. **The ordinary way.** None of the 19 paths is in `HAND_LANDED_FILES` or `HAND_LANDED_DIRS` (`scripts/owner_land.py:86-87`), and none is under `docs/exchange/`.
2. Apply `package_i20b_land.diff` on main as it then is, and compare with the sums in `landing_paths.txt` (both cases are there).
3. `todo_edit.diff` is valid on `e08f9ba`. Once another item's to-do edit is in, remake it by hand: this top line on top, row B224 as it stands here. The three places that give item 54 its hash fall away if an earlier landing has filled them.
4. Fill in `@DATE@` (the landing day, twice) and `@HASH@` (the main commit it lands on, once).
5. Run `PROOF_LIST_i20b.md`, the needed-first files first. A `PROOF_RECORD.md` from the finisher is a 20th path.

Attacks and reviews: l139a (BREAK 0, GAP 3, NIT 5) on the round before; Beta X-M1-ITEM20B R1 (Q1 and Q2 OBJECTION LIVE, Q3, Q5 and Q6 SUGGESTION, Q4 NO OBJECTION); s832a on this package. Beta has not seen the last pass.
