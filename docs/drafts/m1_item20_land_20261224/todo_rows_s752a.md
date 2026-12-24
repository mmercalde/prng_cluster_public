# The to-do rows, old and new text (s752a)

Against `docs/TODO_CONSOLIDATED.md` on `c7f34e3`. Applied as `todo_edit.diff` (3 lines changed, 4 lines added: the new currency line, a blank line, the two new rows). Line numbers: old on `c7f34e3`, new after the edit. Nothing else in the file changes.

## 1. Item 20's own row (replaces the open row; no second row)

**Old, line 184:**

| — / not placed [track A; lane WATCHER] | Chapter 13 `.previous_diagnostics.json` is written in place, no lock or rename (`chapter_13_diagnostics.py` `save_diagnostics`). Concurrent Chapter 13 runs can leave it unreadable; later cycles then fail until it is repaired | NEW 2026-11-30 (fix-6 attack P1). Still OPEN at `62b3ad7`: `save_diagnostics` writes in place (`chapter_13_diagnostics.py:1108-1115`); item 6 keeps one writer per loop workspace (plan v4 §7 P4, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:767`), and P4 is to close before the recurring counted route. Counted grades not lost; cost is lost Chapter 13 diagnostics and triggers while broken, so a regime-change signal could be missed. Fix: atomic write (temp file + rename) under a lock | s17d `ATTACK_GRADING_FIX6_20261130.md` P1 |

**New, line 186:**

| B??? / Chapter 13 saves its previous result safely (M1 item 20; fix-6 attack P1; item 6 precondition P4; item 7 check H11) [track A; lane WATCHER; M1] | Each Chapter 13 run compares itself with `.previous_diagnostics.json`, which was written in place with no lock. A crash or a second run at the same time could leave it unreadable, every later run then failed until someone repaired it, and a regime-change signal could be missed; two runs at once could also lose one legacy miss; and one storage error on the lookup was taken for "no file", so the miss count started over (Beta R1 Q1). Counted grades were never lost. The repair: the file is replaced in one step (temporary file, sync, rename, folder sync); both programs that save hold `.previous_diagnostics.json.lock` from before the read until after the save; a second run is refused at once, naming the holder, before it grades or saves; only a file that is truly absent starts the count over, and any other failed lookup or unusable file stops the run, is left as it is, and the error names it and the repair; an output may not be the file or its lock; the daemon does not start a cycle while it cannot take the lock, so the flag waits for the next poll (a draw is still lost if a newer one becomes the latest first, L11). No switch: a good run writes the same bytes as before. Stated limits (READY): a run that fails after its miss is saved is counted twice by a legacy rerun, and in the daemon a failed history write or flag removal repeats the draw by itself (L13); on the sealed route a failed look after the grade is written skips that draw's triggers, with `--sealed-write-back` off as well as on (L18). Beside B161 (only with `--sealed-write-back on`): the write-back runs after this lock is released, and the package adds ways into row B213 (READY, L18) | DONE this commit (2026-12-24). BUILT on `d1ec02e` (s670a, 2026-12-23), attacked (s675a: 1 BREAK, 2 GAPs), fix round 1 of at most 2 (s686a), attacked again (l007a: 0 BREAK, 1 GAP, a stated limit), refitted to `a682fa7` (s729a), checked (s735a), Beta R1 2026-12-24: one LIVE objection (Q1), fixed in round 2 of 2 on `b7c5e93` (s743a: 89 of 89 and 10 of 10 tests, 9 of 9 planted faults caught); attacked (s748a: no single storage error resets the saved streak; 2 BREAK that main has too, outside the package, in their own row (B1, B2); its GAPs and NITs stated in the READY); records corrected and landing set built on `c7f34e3` (s752a, documents only). Landing proof by the finisher, with `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py` and, alone, `tests/test_hash_fields_b7_b9_b10_b11.py` on VM101. Restart any running Chapter 13 daemon after landing. Open for the owner: the ten questions in READY_i20_s729a.md, and whether to fix B1 and B2 now. P4 closes with this landing | `docs/drafts/m1_item20_land_20261224/READY_i20_s752a.md`; Beta X-M1-ITEM20 R1; `docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md` P1; `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:767` |

Built from s743a's draft row (`s743a/todo_row_s743a.txt`), with: the limits L13 and L18 in one sentence of the 'What' cell; s748a and s752a added to the status; 'DONE this commit (2026-12-24)' at the head of the status, as the landing check expects of the landing's own row; the record pointer set to the landing folder. The number is left as `B???`, as s743a drafted it; the advisor places it.

## 2. New row: B1 and B2 together, with the same `exists()` list (number left open)

**Old:** none.

**New, line 500** (after row B214):

| B??? / Chapter 13, one failed look at a file is taken for "no file": the draw flag (B1) and the prediction pool (B2) (s748a B1, B2; M1 item 20 L21) [track A; lane WATCHER] | On main today, and outside item 20's package. **B1, one failed look at the draw flag makes the daemon count one draw twice:** after a good daemon cycle, `_clear_new_draw_flag` asks `os.path.exists` (`chapter_13_orchestrator.py:343` on `c7f34e3`; `:345` after item 20). One storage error there reads as "no flag", so the flag stays and the next poll processes the same draw again: one draw moved the streak from 4 to 6, both cycles reported success, and the log showed no error. **B2, one failed look at the prediction pool saves a hit as a miss:** `load_predictions` (`chapter_13_diagnostics.py:151`; `:155` after item 20) goes through `load_json_safe`, whose `os.path.exists` (`:96`; `:100` after item 20) takes one storage error for "no file" and returns an empty pool: a run that was a hit saved a streak of 5 in place of 0, exit 0, with no error; a retry gives 0. The same `exists()` pattern elsewhere in the two programs, by reading, not tested (`docs/drafts/m1_item20_land_20261224/s743a/CHANGES_s743a.md` part 3): the halt files (`chapter_13_orchestrator.py:267`, `:272`, `:1410`), an error reads as "no halt"; the flag check (`:323`), an error reads as "no flag" and the draw waits; the other inputs of `chapter_13_diagnostics.py` through `load_json_safe`, the default is used | OPEN 2026-12-24, not placed; no work done. Measured by s748a on item 20's package and on main alike. Whether to fix now is the owner's choice (item 20's fix rounds are used up) | `docs/drafts/m1_item20_land_20261224/READY_i20_s752a.md` L21; `docs/drafts/m1_item20_land_20261224/s748a/ATTACK_s748a.md` B1, B2 |

## 3. New line: `run_soak_c.sh:306-313` (stated, no work now)

**Old:** none.

**New, line 187** (just after item 20's row):

| — / not placed [track X; lane -] | `run_soak_c.sh:306-313`, its step 4 "Clean State", deletes every `*.lock` file under the working folder that is older than 60 minutes (`:310-313`) without asking whether a run holds it. If it does so while a Chapter 13 run is active, a second run can start beside the first and one miss can be lost (Beta X-M1-ITEM20 R1 Q7; M1 item 20 L19). Line `:306` also removes `pending_approval.json` and `new_draw.flag` | Stated 2026-12-24; no work now. Do not start that script during a Chapter 13 run | `docs/drafts/m1_item20_land_20261224/READY_i20_s752a.md` L19; Beta X-M1-ITEM20 R1 Q7 |

## 4. Two cells that the last landing (B35, `b7c5e93`) left saying 'this commit'

**Row B202, old line 484, new line 487:** the cell 'DONE this commit (2026-12-24)' becomes 'DONE `b7c5e93` (2026-12-24)'. Nothing else in the row changes.

**The currency line, old line 5, new line 7:** '**Brought current 2026-12-24 at this commit**' becomes '**Brought current 2026-12-24 at `b7c5e93`**'. The rest of that line is unchanged.

## 5. How the text meets `scripts/todo_landing_check.py` (by reading; the script was not run)

s752a runs no program of the repository. I read the whole script (347 lines) and checked its rules against the edited copy with my own text commands. The finisher runs the script itself, in NEW, in a tree with real history (`--base HEAD --include-untracked`).

| Rule (script line) | What it asks | How this text meets it |
|---|---|---|
| C1 (`:153-169`) | a change to a non-doc file needs a change to the to-do file | the package changes `.gitignore`, two Chapter 13 files and two tests; the to-do file changes too |
| C2 (`:172-184`) | no table row says "this commit" unless this landing changed it | after the edit one row says it: item 20's own row (line 186), which this landing changes, so the script prints a NOTE "hash to fill in after landing". Row B202 said it since the B35 landing (`b7c5e93`) and would FAIL unchanged; its cell now names `b7c5e93`. The two currency lines are not table rows; C2 does not read them |
| C3 (`:187-200`) | every backticked hash after LANDED, landed, commit or at in a section 0 row resolves | every such hash in the edited file was checked with `git cat-file -e <hash>^{commit}` in this worktree: all resolve. The new rows name `c7f34e3` and `b7c5e93` only after "on" or "at" |
| C4 (`:203-225`) | the first "Brought current <date> at `<hash>`" line in the first 30 lines resolves, is an ancestor of the base and at most 15 commits behind | the new line 5 says "at this commit", which the pattern does not match; the first match is line 7, `b7c5e93`, an ancestor of `c7f34e3`, 2 commits behind it. If more than 13 commits land before this set, C4 fails until the line is brought current |
| C5 (`:228-245`) | a section 0 row with status LANDED and a multi-part "What" must not say not built | no new status starts with LANDED (item 20's says DONE) |
| C6 (`:256-284`) | a row whose status says NOT BUILT / NOT STARTED must not call an existing .py or .sh file new or absent | none of the three statuses says NOT BUILT or NOT STARTED ("DONE this commit", "Stated 2026-12-24; no work now", "OPEN 2026-12-24, not placed; no work done") |

The section rule: rows at lines 186, 187 and 500 are all in section 0 for the script, because its section pattern (`:57`) does not match "## 0b." and so keeps section 0 until "## 1.".

**If main moves before landing:** the edit is anchored on the text of the B202 row, the currency line and the open row. A landing in between that adds its own "at this commit" currency line, or changes row B202, means the edit must be refitted. `git apply --check` of `todo_edit.diff` on `c7f34e3` is clean.

**New currency line, line 5** (then one blank line):

**Brought current 2026-12-24 at this commit** by the lead: the M1 item 20 row DONE (Chapter 13 saves its previous result safely; Beta X-M1-ITEM20 R1, its one LIVE objection fixed; record `docs/drafts/m1_item20_land_20261224/READY_i20_s752a.md`); a new row for s748a's B1 and B2 (number to place) and a line for `run_soak_c.sh:306-313`. Row B202 got its landing hash `b7c5e93`. Section 1 counts not recomputed.
