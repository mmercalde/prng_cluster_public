# l222a: the one read of l215a's two corrections in item 16

**Verdict: both corrections do what was ordered. BREAK 0, GAP 1, NIT 3. The set is ready for the proof.**
- A whole seal is never sealed a second time, whichever records of its cycle are lost.
- A missing grade no longer costs the draw its count or the next pool, with item 24 on or off.
- Left over (GAP 1): a seal that was itself **cut short**, with both records lost as well, is still written a second time. It was the same before, and practically never happens.

Base: c6ed5ce, then the whole row (26, the join, 27, 19, 4, 43 + 35, 8, M2, 24, the attribution), then `package_i16_land.diff`. All applied without a shift; `SHA256SUMS_lead` gave no error.
L = `agents/watcher_loop.py`, S = `scripts/stage_release.py`, T = `tests/test_loop_real_cycle.py`, lines on that tree.

## Prior record

**Searches:** `grep -rlF` for "a whole seal wins", "_step6_never_sent", "checked final grade exists", "INTAKE_LOG_UNREADABLE", "partial_seal" and "sealed twice" over the catalog, `TB_RULING_*` (requests included), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md` and `docs/exchange`. Hits only for the last two words, in the exchange papers of items 16 and 27 (seen as file names). Read: l205a's read, l215a's report and difference, the set's READY.

| Item | Label |
|---|---|
| The double seal, the missing grade, the third sentence, the red test | ALREADY RECORDED (l205a, s871a, l215a) |
| GAP 1, NIT 1 to 3; that a lost candidate pointer does not lead to the third sentence | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/` (ruling files), the hosts, SER8, the private repository, the rest of `docs/drafts/`.

## What TFM can do now that it could not do before

Both only once `loop_real_mode` is on.
- A draw whose pool is wholly sealed keeps that one seal and hands it on, also when both records of its cycle are lost (L:2245, L:2271, L:2281; T:1905).
- With item 24 on, a grade missing for one look is made again at the next. The draw is counted and the next pool is sealed (L:3007-3009; T:1929).

## 1. The double seal (`probe_g1.py`)

Each case: the loop dies right behind Step 6, records are lost, then two more starts. Lost: nothing, the journal, the boundary, both, both and the decision, both and the context, all four.

| The seal | Before the fix | Now |
|---|---|---|
| Whole; both lost, before the draw | sealed twice, `partial_seal` | one seal; stops, he is told once; after the written step it is handed on |
| Whole; both lost, after the draw | one seal, but thrown away as `seal_too_late` | one seal, handed on after the written step |
| Whole; one record lost | one seal | the same as before |
| Abstained; journal or both lost, before the draw | not run | one seal, handed on after the written step |
| A line cut in the middle; both lost, before the draw | not run | Step 6 runs again; one whole line, `COMPLETE`. Right |
| Whole line, no receipt; both lost, before the draw | written again | **the same: GAP 1** |
| The same, after the draw | not run | nothing written, `seal_too_late` |

**Is a cycle ended that should go on? No.** Dead between the release and Step 6, with or without an old cut line in the ledger, and with journal, decision or both lost: all eight cases go on and seal once.

**The price:** with both records of a whole seal lost, the loop now waits for a person (one written step). Before, it went on by itself, but with the seal spoiled or thrown away. Losing the journal alone always needed that step.

## 2. The missing grade

`probe_sentences.py` lists every "not ready" of the release program from its source. The five that mean a missing grade begin exactly as the loop has them: S:1572 and S:1634 (item 24 off), S:2069, S:2071, S:2073 (on). The others are not taken for a missing grade, and should not be: the delay (S:1679), a stage at work, the time limit (S:2120).

By run, with 24 on: after "grade still waiting for" and "seal needs grading first" it is graded once more, released, counted, and the next pool is sealed. The first of them also by my own probe. With 24 off: `test_q3_one_failed_look_of_the_grader_changes_nothing`, 4 passed.

**If the program writes another sentence:** no second grade. He is told after 24 hours; after 48 hours the draw leaves as not counted (`WAIT_TIMEOUT`), and the next pool is missing. This is what happened before the fix. A changed sentence would not go unnoticed: T:1929 runs the real program for all three.

## 3. The third sentence, for the record

**The loop's own route does not reach it; I found no steps that do.** It needs a final grade of the same draw on another version while this one waits. The stage program refuses a second version while one waits. I also tried the nearest accident, a candidate pointer lost after the grade, with a new stage behind it (24 on):

| New stage | Answer |
|---|---|
| the same draws, version file kept | the same version again; released |
| the same draws, version file lost too | `FIRST_PUBLICATION_CONFLICT` |
| one day more | `CANDIDATE_KEYS_CHANGED` |

So it takes Chapter 13 run by hand on another version, as T:1929 does.

**What he would see:** `RELEASE_WAITING` once and `LOOP_RELEASE_WAITS` once a day. The version is never released, also not after 48 hours, and no pool is sealed. **What he would have to do:** no written step clears it. The only command I know that would pass it is `--backlog` by hand, which releases without a grade (l205a's G2); I did not run it in this state. It would need the lead.

*Seen beside it, not part of the two corrections:* in the first case the version is released, but the loop then refuses every start with `RELEASE_NOT_SEEN` and seals nothing until a person acts.

## 4. The one red test with item 24 on

**The behaviour is safe and only the expectation is old.** Look by look: item 24's release program refuses while the log is shut (`INTAKE_LOG_UNREADABLE`), so the loop ends and he is told; without 24 it waits a look. Once the log opens, the next start grades again, releases, counts the draw and seals the next pool, exactly as with 24 off. Nothing is lost.
One limit stays, and the READY has it (open point 2): a person must start the loop again. If nobody does before the next draw, that pool is missing.

The change of the test: `test_only_shut_log_item24.diff` (also in the set's `records/`). It runs the test with 24 off and on and expects the refusal: 4 passed. **Not put into the package.**

## 5. The set

`m1_item16_landing_set_s871a/`: this read and the test's diff are in `records/`; the READY's review line, both lists and the sums are brought to it. Package, tests, to-do edit and commit message are unchanged. The commit message does not name this read.

## Findings

| | Where | What the run shows | In an ordinary week | Smallest correction |
|---|---|---|---|---|
| **GAP 1** | L:2245, L:2281 | A seal cut short **and** both records lost, before the draw: Step 6 writes again. With two arms and only the primary's receipt written, the primary arm then has **two lines with a receipt**. The cycle ends `COMPLETE_UNSEALED` and he is told. Same before the fix | Practically never: the receipts are one write, that write must be cut, and two files lost | At both places ask "no ledger line of this cycle" instead of "not a whole seal". Tried and taken back: no second line, my 12 cases right; the test files were not run with it |
| NIT 1 | L:2281 | No test I ran sees it when the last part of this line is missing (plant B). An old cut line plus a lost decision would then stop the cycle | Tests only | One case: old cut line, dead before Step 6, decision lost |
| NIT 2 | L:2245 | No test sees it when an abstained seal does not win (plant C); it would be sealed twice | Tests only | An abstained case in T:1905 |
| NIT 3 | T:956 | Its expectation is old with item 24 on (section 4) | Tests only | The diff |

## Planted faults (`plant.py`)

| Planted | Caught by the changed tests |
|---|---|
| A, L:2272: with the decision lost too, the seal is not asked | yes |
| B, L:2281: an old cut line ends the cycle | **no**; nor by 14 older cases of the file. My probe sees it |
| C, L:2245: an abstained seal does not win | **no**; the file has no abstained seal. My probe sees it |
| D, L:3009: one sentence misspelt | yes |

**2 of 4.**

## What I ran

One test process at a time, two threads. Highest peak 0.63 GB; nothing was killed for memory.

| Run | Result |
|---|---|
| The changed tests, by name (T:297, T:1905, T:1929) | 7 passed |
| `test_q3_…` in the same file, 24 off | 4 passed |
| `test_loop_attribution.py` | 1 passed (627 MB). Red at first, because my scratch tree was no git repository; put right and run again |
| `probe_g1.py`, now / before the fix | 51 of its 81 cases / 10 cases |
| `probe_sentences.py` | 9 cases. One stopped at first on a print line of mine; put right and run again |
| The changed red test, 24 off and on | 4 passed |

- **Fixed paths:** none of the files names `/home/michael/distributed_prng_analysis`. Streams, pointers and ledgers lie under pytest's `tmp_path` (`stream` at T:148; `test_loop_attribution.py:96-99`), which I set to my scratch folder.
- **Not run:** the rest of `test_loop_real_cycle.py`, 30 cases of my own table (mostly abstained and cut seals after the draw), the real Step 6, anything of items 45 and 47, any training.
- **Said openly:** the tool asked several times for test parts side by side; I kept to your rule of one at a time. The scratch tree got its own `git init`, an index, `c6ed5ce` as HEAD and read access to the main object store. In my worktree nothing was staged or committed.
- **Later than asked:** more than the 25 minutes.
- **Removed:** `/tmp/l222a_scratch`, my only scratch folder (two trees).

**Limits:** Step 6 is a stand-in everywhere. The records were deleted right after the loop's death, not during a write. That the grader counts only the first of two lines (GAP 1) is from its own description (`pool_contract.py:1832`), not from a run.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
