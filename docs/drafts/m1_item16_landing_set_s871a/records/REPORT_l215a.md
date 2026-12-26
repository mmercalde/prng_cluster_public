# REPORT l215a: two fixes in item 16

HEAD `c6ed5ce`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint, exit 0.

## Prior record

- **Searches:** `grep -rnE 'grade still waiting for|seal needs grading first|checked final grade exists|_step6_never_sent'` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (requests included), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`: no hit. Read: `READ_l205a.md`, s871a's READY, report, brief and probes, `READY_l199a.md` from "Q3" on.
- **G1 and point 1:** ALREADY RECORDED (l205a; s871a's READY). **That a second grade does not help after the third sentence:** NEW. CHANGES A RULING: none.
- **Not searched:** `logs/` (the ruling files; the owner's "Yes" is quoted from the order), hosts, SER8, the private repository, Beta's review itself.

## What TFM can do now that it could not do before

Both only once `loop_real_mode` is on. L = `agents/watcher_loop.py`, T = `tests/test_loop_real_cycle.py`.

1. **No draw is sealed twice when both records of its cycle are lost** (L:2245, L:2272, L:2281; T:1905). A whole seal wins, also when `decision.json` is lost too. The cycle then ends as when the journal alone is lost: it stops, he is told once, and the written step hands it on. Before: a second seal, `COMPLETE_UNSEALED partial_seal`.
2. **A missing grade no longer costs the draw its count or the next pool, with item 24 on** (L:3007-3010; T:1929). Run for all three sentences: true for "grade still waiting for" and "seal needs grading first".
   **Not true for "checked final grade exists".** The loop does grade once more, as ordered, but the grader never grades a finally graded pool line again. The final grade stands; the version stays unreleased and no next pool is sealed. The same before the fix (`records/third_sentence_l215a.txt` in the set). In the loop's own route no second version is graded while one waits; the test had to make that grade. The cause lies between the grader and the release program, outside this order: **for the lead**.

There is no one fixed word in the refusals, so the three beginnings are used as the release program writes them.

## The three reds of s871a

| Test | Now |
|---|---|
| `test_q3_…[producer, the whole first grade]` | green, by fix 2 |
| `test_exit_3_waits_and_tells_once_in_each_period` | green: delay 2 days instead of 4, and its looks moved to fit. With 2 days no second notice can come before the release; that check now stands in the third-sentence case of T:1929 |
| `test_a_grade_without_the_outcome_known_log_is_made_again[False]` | **still red with item 24 on**, left as ordered |

## What I ran

One test process at a time, two threads. Highest peak 0.58 GB; nothing was killed for memory.

| File | Result |
|---|---|
| `test_loop_real_cycle` | 168 passed (162, and 6 new cases), in 18 parts |
| the same with item 24's settings loaded | 167 passed, 1 red (above); of the old 162, 161 green |
| `test_loop_real_mode` / `test_b140_loop_staged_name` / `test_loop_entry_real` | 83 / 38 / 2 passed |
| `test_practice_loop_item54` | 64 passed, without the three-retrain case |
| the new cases on the old program | 5 red, 1 green. The green one is the reference case, the journal alone lost |

- After the full runs I changed the third-sentence case (one more look) and ran the seven cases of the changed tests again in both forms: green. The program file did not change after the first full run began.
- The package gives all 16 files byte for byte on the row; `delta_l215a.diff` gives the same bytes on `package_i16_land.diff`. Only two files differ from s871a's package.
- The to-do edit runs behind the whole row (11 edits, new row B238); `scripts/todo_landing_check.py`: passes with `c6ed5ce` for the hashes that do not exist yet; the join's Beta answer was a made-up line.
- **Fixed paths:** none of the five files names `/home/michael/distributed_prng_analysis`. Their streams, pointers and ledgers lie under pytest's `tmp_path` (`stream` in T, `Real.__init__` in `test_loop_real_mode.py`, `box` in `test_loop_entry_real.py`, `test_practice_loop_item54.py:29`) or a temporary folder (`test_b140_loop_staged_name.py:69`).
- **Not run:** `test_loop_attribution` and `test_watcher_loop_lane_a` (they use the changed file; not in the order, owed at the landing), the rest of the proof list, the real Step 6, anything of items 45 and 47.

## Said openly

- The scratch tree in `/tmp` got its own `git init`, an index, `c6ed5ce` as HEAD and read access to the main object store, because two test files ask git for the file list. In my worktree nothing was staged; no commit anywhere. The two changed files are in the package and the delta, not in the worktree itself, because the row beneath them is not on `c6ed5ce`.
- Twelve cases of the practice file were red at first, because that scratch repository had no HEAD yet; put right and run again, green.
- The tool asked several times for test parts side by side. I kept to your rule; a lock enforced it.
- It took about 45 minutes, not the 40 you asked for; most of it was the test file run twice.
- Nobody but me has read the delta.

## Limits, and "on"

G2, G3 and s871a's point 2 stand as stated limits. What forbids "on" and which run turns it on: the READY, unchanged except that point 1 is closed. Scratch removed (`/tmp/l215a_scratch`, both trees). Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

ITEM 16, TWO FIXES: second seal with both records lost no; a missing grade costs the count no, the next pool no (sentences 1 and 2; after the third, "checked final grade exists", the version still waits and the next pool is not made, as before); each test red before yes; with 24 on 161 of 162 green (167 of 168 with the new cases); anything else changed no; program lines 8 (4 removed); ready for the read yes
