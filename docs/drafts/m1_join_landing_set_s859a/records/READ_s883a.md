# READ s883a: the join's correction (`delta_s881a.diff`), read by somebody who built none of it

**No BREAK. Beta's three faults are closed and the package can land.** One rare gap is left. One sentence of the landing text is not true because of it.

## Prior record

- **Searches** in the test tree, `grep -rlE` over the catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, backlog, leads and `docs/exchange`: `loop_trigger`, `X-M1-JOIN`, `PROMOTED_MODEL_NOT_COPIED`, `PROMOTION_UNFINISHED`, `live counterpart`: 0 files each. `torn|half-written`: 46 files, not opened. The old audit words: whole tree.
- **Read:** Beta's review, `READY_s881a.md`, `TABLE.md`, the delta; in part `ATTACK_l185a.md`.
- **ALREADY RECORDED:** Q3, Q4, Q6, Q7 (Beta). The case behind GAP 1 in general (Beta, Q4: keep the last good checkpoint for an incomplete swap). The wrong word "old model seals" after a cut (`ATTACK_l185a.md`, GAP 2). **NEW:** that GAP 1 contradicts the landing text, and the NITs. **CHANGES A RULING:** none.
- **Not searched:** `logs/`, git history, hosts, the private repository.

Base c6ed5ce, item 26, `package_s881a.diff`: applies, sums as in `TABLE.md`. Input sums: no fault.

## Findings

**GAP 1. One draw can still be sealed with the old model while the new one is live.** It needs the `PROMOTED` line itself to fail: the write is refused once, or the machine goes down in the middle of it. The model files are then live, but the journal does not say so, and `_promotion_to_copy` (`agents/watcher_loop.py:2189`) looks for that line only.
- **Runs** (`out_q4.txt`): both cases seal one draw with the old model. The next draw seals with the new one. No second training, no double seal.
- **The landing text says** "Once a new model is live, no draw is sealed with the old one" (`landing_texts_s881a.diff`). That is not so here.
- **Smallest correction, either one:** add to that sentence "except one draw, if the promotion's own journal line could not be written". Or `correction/gap1_promoted_line.diff` (11 lines added, 1 removed): the cycle stays unsealed and the next start seals with the new model. Tried: both cases closed, and 12 of the package's cases green with it. It stops the run where Beta wanted the last good model kept, so I recommend the sentence.

**NIT 1.** 5 of 9 planted faults pass the package's cases (`out_plants.txt`). The model file, the rows and a replaced live record are each compared by the code, but no case would notice if one were not.
**NIT 2.** A main stop that comes after the `PROMOTING` line does not hold the going live back: the renames finish and the model is live and whole. The seal waits. The last look at the stop is just before that line.
**NIT 3.** Limit 1 of the READY says a stop uses up the pause and the cap. If it comes at the start of Step 3, only the pause is used.
**NIT 4.** The package's `person` test compares this build with itself, the hand-over taken out. I compared with the tree without the join, see 5.

## The five questions

1. **Q3, closed.** Main stop at six other moments (`out_q3.txt`): before the approval, at the start of Steps 3 and 5, while the copies are laid beside, between `PROMOTING` and `PROMOTED`, during the loop's copy. Nothing was half live. After lifting the stop every run went on; a retrain stopped before the approval was done then, one cut off later was not repeated. The new question is asked only with the practice loop's word: the daemon's call has none (by reading, and the package's case).
2. **Q4, closed.** Each of the four files failing twice, then the pause file and the checkpoint once: ten failing starts, no seal, then one seal with the new model and one training. Four kills in one cycle: the same. Live files changed or removed before the copy: refused until the right ones are back (READY, limit 2). Two promotions of which the first was never copied: I found no way to that state and did not build it.
   **The other side: no ordinary run was stopped.** After an accepted and after a refused retrain I left half a journal line, a foreign file, a folder with a journal's name, no live record, no live folder, and moved the switch to `person` and back: 12 of 12 draws sealed. By reading, a journal or checkpoint that cannot be read at all does stop the run. A changed clock was not tried.
3. **Q6, closed.** Refused: another model, a changed model file, changed rows, a broken record, the first model behind an advanced checkpoint. The package's cases cover the empty folder. Let through: the same record in another key order, under a full path, or with NaN in it. Two runs of 14 draws with mixed outcomes went through: 6 accepted and 2 refused; 4 accepted, 3 refused and 2 with a failed training. The right counterpart was never refused. Rows with the same content but other bytes are refused; I found no ordinary step that rewrites them so.
4. **Q7.** Beta's words, letter for letter. No program reads the old ones; one old draft names the field.
5. **`person`** (`out_person.txt`): no file more or less than without the join. Different: the five changed programs, the new audit sentence, a process number and my two folder names. Times, ids and sums are masked.

## Tests

One process at a time, no card, no training, highest memory 586 MB, nothing killed for memory.

- **`test_practice_loop_item54.py`: 70 of 70 passed,** in parts. Three calls hit my own time limit and were run again in smaller parts. All its pointer and ledger names lie in made-up folders.
- **The 11 further test files: none run, all left for SER8.** My closer look at them was refused twice. The first refused command held names your brief forbids in a command; that was my mistake. The second was refused by the automatic check. I did not run files that I could not check.
- **One stand-in of mine:** the test tree has no commit, so `rev-parse HEAD` is answered with the base sum (`s883_head.py`).
- **Not shown:** real Steps 3, 5 and 6, real votes, the real clone maker. Nothing here measures hit rate.

Scratch: `/home/michael/s883a_scratch`, removed.

THE JOIN, THE READ: BREAK 0, GAP 1, NIT 4; Q3 closed yes; Q4 closed yes; Q6 closed yes; an ordinary run stopped by the new lines no; five accepted and refused ones between them go through yes; planted faults caught 4 of 9; can land yes; for the lead: correct one sentence of the landing text (GAP 1), and the 11 further test files have still to run on SER8.
