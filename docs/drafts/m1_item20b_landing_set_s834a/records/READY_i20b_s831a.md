## Prior record

**1. Searches run**, at `e08f9ba`, worktree root: `grep -rlF <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` also matches the requests). Files found: `last_retrain_at` 4, `chapter13_cooldown_state` 3, `new_draw.flag` 10, `ITEM20B` 3, `B224` 7, `s831a` 0. I read the hits in the item's review request, not every file.
**2. What records the subject:** row B224 (`docs/TODO_CONSOLIDATED.md:556`), Beta's review X-M1-ITEM20B R1, and in the inputs POINTS.md, the attack l139a and the READY of l118a.

| Item | Label |
|---|---|
| Points 1 to 5 | ALREADY RECORDED (POINTS.md); the fixes are NEW |
| Limit 1 below (the clock's lead is already over at the next cycle) | NEW, measured |
| Changes a ruling | none |

**3. Not searched:** the hosts, SER8 archives, the private repository, `logs/` and its owner rulings, `docs/drafts/` as a whole.

# READY for its read: M1 item 20 part b, the last small pass (s831a)

Base: e08f9ba644ac26539ce91c08cf7dad38e92a5394, main at the start of this job (`git rev-parse --short=7 HEAD` = `e08f9ba`)
Proof and scratch folders: none kept.
Files: `package_i20b_s831a.diff` (whole, against the base), `delta_s831a.diff` (against the package `a768bbfa...`). Each rebuilds the same five files on a clean tree. `SHA256SUMS_lead` checked clean.
Status: built and tested here; not read, not landed. Hit rate was not measured.

**What TFM does now that it did not do before:** the unattended daemon counts a draw whose pool, or other input, failed to read once. Before, it threw the draw away and asked for a run by hand. It also keeps a true retrain recorded while the held time still lies in the future.

Programs: orchestrator +11 -7, triggers +15 -5, blanks included. No new module, setting, lock or file. New are one method and one mark in memory. O = `chapter_13_orchestrator.py`, T = `chapter_13_triggers.py`, D = `chapter_13_diagnostics.py`, S = `tests/test_chapter13_storage_errors.py`.

## The five points

| # | Before (package) | Now | Test |
|---|---|---|---|
| 1 | O:839-840 always clears the flag | O:717 marks a legacy cycle that a storage error stopped before its grade; O:843 then leaves the flag. The advice (O:363) already says "do nothing for this draw: the daemon tries it again" | Beta's sequence, S:344; S:555, S:623 |
| 2 | O:339 `os.path.exists` hid the error | That look is gone; the look at O:810 counts. If the flag vanished in between, there is no cycle, as before (O:350) | S:233 |
| 3 | T:270 the later time always wins | T:248, T:280: a held time in the future gives way to a file that is whole, has a real past time and a count no larger than the held one. Used at the start read and at the last read | S:853, both reads, with a restart |
| 4 | tests missing | l139a G2 (a) and (b) in one test, S:842. Beta's sequence and the hour-ahead case as above. One more, S:876: an older copy with a larger count is still refused | |
| 5 | 5 blanks | gone; `git diff --check` is clean | |

**Why a repeat cannot count twice (point 1).** The mark needs three things: the legacy route, a storage error (`OSError`), and `generate_diagnostics()` not having returned (`steps["diagnostics"]`, O:489, not set). On that route, everything between the look at the pool and the first write only reads or calculates:

| Lines | What |
|---|---|
| D:1389 | pool: look, read |
| D:1393, 1396, 1399, 1402, 1405 | confidence map, draw history, model data, survivors, policies: read |
| D:1409, 1417 | telemetry, previous result: read |
| D:1427 to 1532 | the grade and the rest, in memory; return |
| O:489 | from here on the mark can no longer be set |
| O:496, D:1558 | the save starts with a check of the paths |
| **D:1561** | **first write** (`post_draw_diagnostics.json`) |
| D:1566, D:682 | the count itself is replaced |

A search of D:85-1535 for calls that write, make, rename or remove a file finds only the save itself (D:675, 681). A failed save, a damaged file and the sealed route stay as they were: flag cleared, run by hand.

## Tests

| Run | Result |
|---|---|
| `test_chapter13_storage_errors` (174 before) | **180 of 180** |
| The 23 changed or related cases on the package before this pass | **12 red**, 11 green (controls) |
| Planted faults: start read not taken; difference check dropped; flag also kept after the grade; count not compared | **4 of 4 caught** |
| `test_chapter13_previous_result`, `test_watcher_trigger_approval`, `test_b160` | 89, 232 and 20, all green |
| `attack_s388a`, `attack_s386a` | 10; 5 and 1 skipped |
| `test_c13_audit_result_g` | 10 of 10; GA2 needs a tree of `2eb65de` and passed with one |
| `test_outcome_known_k125` | 10 of 11; KB2 red |
| `test_b161_sealed_write_back`, 34 of its 52 cases | 32; g8 and g9 red |

- **Total: 588 of 591 green, 1 skipped.** The 3 reds fail with the same text on plain `e08f9ba`: they call `git show`, and an archive tree is no repository. They still have to run on the landing tree.
- **Of the 12 red cases, one is not a proof:** `test_a_failed_look_after_a_failed_removal` is red only because one look is gone and I renumbered its fault. The two G2 faults have no red "before": that behaviour was already right, so the planted faults show it.
- **Changed expectations:** five read errors in S:555 and "the pool alone" in S:623 now expect the draw to be counted by itself. "The save alone" is new there and still needs a run by hand. `test_the_unsaved_mark_ends_with_its_cycle` now uses a failed save.
- **Ordinary runs unchanged:** `same_files_check.py` ran the package before and after with a frozen clock: three cooldown cases, daemon and `--once`, five draws each. After every draw, **every file was the same byte for byte** (only the process id and start time in the lock file were masked).
- **Not run, by the brief:** `test_grading_link.py`, `test_ll6_inference_bundle.py`, `test_ll7_signed_attribution.py`, `test_e2e_vote_ll5.py`, `test_practice_streams.py`, `test_dataset_release.py`, `test_loop_entry_replay.py`, `test_preflight_cleanup_r1_fixes.py`, `scripts/diagnostics/e2e_walk_forward_selftest.py`, the relay's two test files. Also left out: 18 cases of `test_b161` that run Step 6 or Step 1's publication route. l139a's sweep over 263 calls was not repeated.
- **Fixed paths:** a grep found none into the project folder in the files that ran; the `daily3` names in three of them are made-up files in their own work folder.
- One test process at a time, highest 180 MB, nothing killed. Nothing was refused.

## Sentences of the old READY that are no longer true

| Where | Correct now |
|---|---|
| Section 3, "the cooldown is read once more per cycle" (Q6) | That was against the round before. **Against main, one healthy daemon cycle makes two more cooldown reads and one more look at the pool.** The extra look at the flag is gone again (measured: flag looks 2, 3, now 2) |
| Limit 9 | Also true of a storage error on a legacy input: the flag stays, but only the newest draw is graded afterwards |
| Limit 14 and row B224, "after a clock is set back a new retrain can look older and is not taken" | Now only in the cases of limits 1 and 2 below |
| Section 4, 174 tests; the hashes of O, T and S | 180; hashes in `SHA256SUMS_files` |

## Limits

1. **Point 3 works only while the held time is still in the future when the daemon looks.** With a clock one hour ahead and the next cycle ten hours later, the hour is over: the true retrain still looks older and is written over, as before (`logs/lead_already_over.log`). With two draws a day that is a likely case. A clock a day or more ahead is mostly covered. Closing it needs another sign than the two fields, for example the file's own time; I did not build that, it goes beyond the point.
2. A copy from before the retrain whose count is not larger is taken while the held time is ahead. A true retrain is refused if runs by hand have already raised its count above the held one.
3. If the next draw arrives before the retry, the older draw is still not counted: a cycle grades the newest only.
4. A lasting read error is now tried at every poll, with a log entry and a line in the cycle history each time. A draw history that is missing altogether counts as such an error.
5. Q5: no atomic save. It would mean rewriting the save and eight tests, more than this pass allows.
