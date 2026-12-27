# READ s916a: fix round two of correction 2

**No BREAK. BREAK 4 is closed. Three GAPs, three NITs. No third fix round is needed on this read's findings; whether the GAPs are taken in is the owner's choice.**

Base: 72128a7 (first command printed `72128a7`), then `package_s915a.diff` (`18c0f6f7ffd8`), then `console_limitation.diff`; both apply without a shift. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Test tree and scratch: `/tmp/s916a_uvZl`, removed at the end. No program in the worktree was changed.

## Prior record
- Searched with `grep -rnE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`: `sequence_alignment|[Cc]orrection 2`; `marker.*(dangling|link to nothing|deleted|lost|missing)|without a (workspace )?marker`; `asks_for_alignment`; `_retrain_<|retrain's clone|recipe has changed`. Also `asks_for_alignment` over the whole patched tree, all of `docs/` and the inputs.
- Found: `TODO_CONSOLIDATED.md` B235 and B240; `CHAT_BETA_MESSAGES_20261224.md` messages 48 to 53; the READY files of s909a to s915a and the attacks s910a and s913a in the inputs.
- **ALREADY RECORDED:** BREAK 4 (s914a/s915a); the first retrain check after the landing is refused once (s912a, s915a); GAP 1 in part (s915a, end of point 1); GAP 2 in part (s915a, Limits: "read, not run"); a failed target written as zero without the setting (B240). **NEW:** the wider extent of GAP 1, GAP 3, the NITs. **CHANGES A RULING:** nothing. GAP 1 touches Beta's sentence of 5:24 PM and is put to the owner as a question.
- Not searched: git history, the hosts, SER8, the private repository, project files outside the repository, pages on the web.

## 1. New stops, and who meets them: done
My own list was made from the package before `STOPS_s915a.md` was opened (`scripts/list_stops.py`, `logs/own_stops.log`): 45 lines in the program files. Eight of them are the wordings inside `_fault`, which the writer counts as one stop. That leaves **37, the same 37 as his**.

**One of the 37 can be met without the setting:** a marker that is there and cannot be read (`utils/sequence_alignment.py:161`, passed on by Step 3, Step 5, Step 6, the harness and the attribution). It is intended.

By run (`logs/roads.log`, `logs/clones.log`): a live-like folder without a marker, an old practice, a real-style workspace, and a retrain's clone of each. With rows without a place, the job maker, Step 5's guard, Step 6's folder check and the harness's check all go on the old way.

I also looked for stops that are not written as `raise`: the new reads in `loop_attribution.py:66-68`, the new calls in `retrain_check.py` and `retrain_swap.py`, and the fixed sums of the changed files. No new one on a real road. The only program that pins a changed file's sum is `attribution_cycle.py`, and its sum is right.

## 2. BREAK 4, and an aligned practice counted the old way: done
- **BREAK 4 is closed.** Clones were made by the real `_make_clone` and `make_loop_workspace.py create`; only `git` is a stand-in. A clone of a folder without a marker gets its jobs, reaches the fit and votes (the writer's three tests, green). With BREAK 4 put back, the first of the three is red; that run stops there. A clone of an aligned practice keeps the setting, its rows get places, and its recipe equals its source's. My test: 7 passed.
- **In the loop and the retrain: no silent road found.** By run:

| The marker is lost | What catches it |
|---|---|
| before the retrain | `_live_seen`: "one of the two models ... they are not compared" |
| after that look, before the clone is compared | the clone's recipe differs from the one asked for; `run` refuses on that (its `if` is read, the difference is run) |
| after that, before Step 5 | Step 5 writes another recipe; `_bundle` refuses before the new model votes |
| while the scored rows still carry places | Step 3, Step 6 and the harness refuse the rows |

- **By hand there is such a road: GAP 1.** If Steps 3, 5 and 6 are started by hand on rows without a place, all of them go on the old way and nobody says a word, in each of these cases:
  1. the practice's own marker is deleted or renamed
  2. its `practice` part is gone (the loop's reader still accepts that marker)
  3. a clone whose source marker is deleted
  4. a clone whose source folder was moved
  5. a clone whose own marker is deleted
  6. a clone whose marker has lost its `source` line
  7. a clone that was renamed, or made by hand under another name

  The only thing left that knows better is the old model's record, and Step 5 replaces it. The writer names case 3 only. Cases 3 and 4 were refused before this round in the clone's readers; that refusal was BREAK 4 itself, because a live folder looks the same.
- These cases do stop: a moved practice folder, a misspelt value, a damaged marker. A path through a link works as it should.

## 3. A marker that is a link to nothing: done (GAP 2)
The writer is right. In that folder:

| | Placed rows | Rows without a place |
|---|---|---|
| Step 3 | refuses | refuses |
| Step 5 | **goes on; the record does not name the rule** | **goes on; the record does not name the rule** |
| Step 6 | refuses | refuses |
| Harness | refuses with that new record | refuses |

So no wrong vote comes out, but a training is spent and the model in the folder is replaced by one that cannot vote. If the link is in the *source* of a clone, Step 5 refuses too. Proposal: one line, `os.path.lexists` in place of `.exists()`.

## 4. Five planted faults of my own: done, 1 of 5 noticed (GAP 3)
Each was run against the two test files T and L (116 tests). The four that passed were then planted together against the loop test P (14 tests, all green). The other suites were not run with them.

| Fault | Noticed | What it would do |
|---|---|---|
| `setting_of`: the clone does not ask its source | **yes** | |
| `_marker`: `lexists` becomes `exists` | no | a link to nothing reads as off everywhere |
| harness: its own folder is no longer handed to the check (`e2e_vote_harness.py:1262`) | no | rows without a place vote the old way in an aligned practice, if the model's record does not name the rule |
| `retrain_swap.py:80`: the rule's program is not in the recipe | no | two models made by different versions of the rule count as the same recipe |
| Step 6's main: rows against the model's record (`:2304`) | no | by reading no wrong vote: `:1308` asks the same again, but it ends in a traceback |

The programs are right in all five places; what is missing is a test. One slip of mine: the third no's fault was still in the tree when the fifth ran alone. Both stayed unnoticed, and the tree's sum was right again before the runs on P.

`proposal_s916a.diff`: 1 program line and 18 added or changed test lines. Checked: green as a whole; red for each of the first three "no" faults, and red with Step 5's line as it is now.

## 5. The tests of the delta: done
- The delta's own tests are red when the named thing is broken: BREAK 4 put back, and the retrain's first look taken out.
- Limits of the stand-ins: `git` copies the working files, so "the clone holds the committed programs" is not tested there. The fit's stand-in ends the process on arrival, so that test shows Step 5's guard was passed, not what the record says. `test_meta_optimizer` and `test_vote_harness` run a cut-out block of the program with made-up objects; the harness's real call with its folder is tested nowhere (GAP 3).

## 6. `asks_for_alignment`: done
No hit in the patched tree (programs, tests, documents). It stands only in earlier reports and diffs, and in the check script `real_unchanged.py`.

## 7. The console: done
The marker was damaged in seven ways beside a whole run (cut off, a list, `practice` null, link to nothing, a folder, not readable, not UTF-8), and once left out. Each time the import ended with 0, both runs were shown with 14 graded draws, and the whole run kept its setting. The JavaScript was read, not run (no `node`).

## NITs
1. `STOPS_s915a.md` names two lines slightly off: `SA:129` is 128, `retrain_check :491` is 489.
2. Console: `practice` null is shown as "off", while the programs refuse that marker. An aligned run with a damaged marker gets the sentence about the old discrepancy, which is not true for it; for six of the seven kinds the reason stands under "Not shown".
3. Step 5 takes placed rows in a folder without the setting and says nothing; Steps 3 and 6 refuse them. Every vote afterwards is refused.

## Tests
| File | Result |
|---|---|
| T `test_sequence_alignment_s909a` | 99 passed |
| L `test_sequence_alignment_lines_s913a` | 17 passed |
| P `test_practice_loop_aligned_s911a`, in five parts | 14 passed |
| C `test_console_o2_practice` | 17 passed, 12 skipped (`node`) |

One test process at a time, in the foreground; highest peak 1.19 GB; nothing was stopped for memory. Paths were searched first: every hit stays in made-up temporary folders.

**Not run, by order:** the comparison "off equals main" over the kinds of folder. This read therefore does not say that real draws are unchanged byte for byte; it says that no new stop stands on a real road except the damaged marker.

## For the owner
1. GAP 1: is it accepted as a stated limit that an aligned practice with a lost marker, worked on by hand outside the loop, is counted the old way? A check for it would be a new gate, so none is proposed.
2. GAP 2 and 3: take in `proposal_s916a.diff`, or leave them as stated limits?

READ OF FIX ROUND TWO: new stops 37, of them on a road without the setting 1 (a marker that is there and cannot be read); differs from the writer's list no (two line numbers only); BREAK 4 closed yes; an aligned practice counted the old way without a word: yes (only by hand, outside the loop and the retrain: Steps 3, 5 and 6 on rows without a place after the marker, its practice part or the clone's tie to its source is lost); planted faults noticed 1 of 5; BREAK 0; GAP 3; NIT 3; not done: none of the seven points (the comparison "off equals main" was excluded by the order)
