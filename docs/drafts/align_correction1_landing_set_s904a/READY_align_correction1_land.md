**What TFM can do now:** a walk-forward vote is counted against the draw it was made for, whatever order the file stores a date in.

# READY: correction 1 of the training alignment (rows B203, B235)

Base: b749211e55621721d12fa5fff93f4a68a6fbefbb, with M1 items 16 and 18 (`ce450024e7d0`), the random control pools (`e5d88b0aaef2`) and the training history on the page (`8af6eaf8648b`) beneath, in this order.
Proof and scratch folders: none left (s904a's are removed).
**Beta's answer:** X-ALIGN-WF R1, 2026-12-26, no objection to all five
**This set does not land before Beta's answer stands there.** `todo_edit_align_correction1.py --final` refuses without it.
**Landing:** the ordinary way. No path is on the hand list (`scripts/owner_land.py:86-87`) or in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`).

## Prior record

- **Searches** on `b749211`: `grep -nE '^\| *(B203|B235) /' docs/TODO_CONSOLIDATED.md`, both rows read whole; `grep -rlE` for the changed paths over all `*.py`, `*.sh`, `*.js`. The wider searches over the rulings, proposals, chapters, audits and the exchange are in `records/READY_s899a.md` and `records/ATTACK_s903a.md`.
- **ALREADY RECORDED:** the fault, the correction and its attack (`records/`); item 26's own correction (row B235); the gate's first real case waits (row B203). **NEW:** the landing form only. **CHANGES A RULING:** none. Beta's `X-E2E-GRADE_R1`:65 asks for the "original zero-based combined record index": the vote keeps its number, the draw it is counted for changes. Beta should be told so (s899a).
- **Not searched:** `logs/` (owner rulings), the hosts, SER8, the private repository.

## What changes

| File | Change |
|---|---|
| `scripts/diagnostics/e2e_vote_harness.py`, `scripts/diagnostics/e2e_grader.py` | vote t is named and counted for the draw at place t in time (midday before evening), not for row t of the file; an edge inside a date is refused when a later draw of that date stands before it in the file |
| `agents/retrain_check.py` | expects that name; item 26's votes stay the same votes for the same draws |
| seven test files and stand-ins | the five made-up cases; the grader's new sum (`e401dc8d8a3b`); stand-ins that named votes by file row |

- **No switch:** these are diagnostic programs, and the correction acts from the landing on. The walk-forward gate's own switch stays off (`configs/walk_forward_gate.json`).
- **Run H is not counted again. The 300-draw records are unchanged.** Old pool files made on dates stored evening first are refused by the new grader, not counted anew.
- Run commands and settings that name the harness's or the grader's sum need the new ones.

## Who built and who attacked

- Built by s899a (package `a98f6b66201a`). Attacked by s903a: BREAK 1, GAP 0, NIT 3; wrong pairs 0 of 991, on main 756 of 991.
- The BREAK was a test: G30 in `tests/test_grading_link.py` named its made-up rows by file row. Its one line is in this package (`1632169e5fcf`): G30 now sorts them by time. Without that part the package is s899a's, byte for byte (sum compared by s904a). **The real file has not been run with it yet: line 2 of the proof list.**
- `PAGE_s894a.md` (the fault shown) and `ATTACK_s896a.md` land with documents set 4 (`docs/drafts/docs_set4_20261226/`). They are not in this set.

## Limits

- The draw order rule lives in `pool_contract.py`, which the grader's own sum does not cover. A counted run records the commit, which does; a `--no-provenance` run does not.
- Outside a repository the grader takes another `pool_contract` when a stranger's stands first on the path (s903a, NIT 2). No place in TFM was found where this happens.
- Two texts in the programs still speak of rows (s903a, NIT 3).
- `utils/step1_screen.py` still joins by row. It stays off.
- Corrections of the 53 inputs (19 compare an output with a draw, 34 more are made from the same outputs) and of the training target are not in this set (row B235).

## Landing

- The package applies without a shift behind the three packages above, before or behind the console's run story, without that one, and on bare `b749211`. No path is shared with the run story.
- The to-do edit puts one dated note at the end of the status of B203 and of B235: behind the notes of documents set 4 when they are there, and also without them.
- When Beta has answered: put the answer in the place of `@BETA@` in this file and in `commit_message.txt`, give it to the to-do edit with `--beta`, and make `landing_list.txt` and `SHA256SUMS` anew.
- Results and what is owed: `PROOF_LIST_align_correction1.md`; lines 1 to 7 come first.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
