# l186a: a live model without its record is not "no live model"

Base: `534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46` (checked first). Input sums: no fault. `package_i59_land.diff` and `package_l177a.diff` applied in this order without a fault; the base held neither.
Proof and scratch folder: `/tmp/l186a` (removed at the end), none else.

## Prior record

**Searches:** `grep -rnE 'item 26|retrain_check|retrain_swap|no live model'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/TODO_CONSOLIDATED.md`, and `grep -rlE` with the same words over `docs/exchange`. `docs/TB_RULING_*` also covers the ruling requests.

| Found | Read |
|---|---|
| `docs/TODO_CONSOLIDATED.md:565` (row B225) and `:15` | in B225 the places that name item 26; none is about a missing record |
| `docs/exchange`: 6 files on item 25 | names only, not opened |
| `ATTACK_l182a.md`, `READY_l177a.md` | in full |

| Item | Label |
|---|---|
| Record gone, model there | ALREADY RECORDED (`ATTACK_l182a.md`, GAP 3); corrected here |
| Tests for its planted faults 4 and 12 | ALREADY RECORDED (`ATTACK_l182a.md`, NIT 1); added here |
| "If comparison cannot be completed reliably, retain the incumbent." | ALREADY RECORDED (owner 2026-12-25, 1:44 PM, as quoted in the brief) |
| Ruling changed | none |

**Not searched:** the ruling files in `logs/`, git history, other drafts, the host, other machines, the private repository.

## What TFM can do now that it could not

**It keeps a live model whose record is missing.** Before, the new model replaced it on the floor of 75 alone, and the reason written was "no live model".

| | Where | Test (`tests/test_retrain_histories.py`) |
|---|---|---|
| A model file of any family without a record counts as a live model that cannot be compared. Nothing is trained and the owner is told once for the request | `agents/retrain_check.py:404` | `:1471`, for each of the five model file names |
| The reason says "the live model's record is missing" | `agents/retrain_check.py:419` | `:1471` |
| Neither record nor model file: still "no live model", the floor decides | `agents/retrain_check.py:404` | `:1446` |

- The model file names are the existing list `MODEL_FILES` (`agents/watcher_loop.py:1044`), not a new one.
- The existing test at `:1446` removed only the record, so it was in the state corrected here. It now removes the model file too.

**Who else asks `has_live_model`:** two places, found by `grep` over all `*.py` files.
- `agents/retrain_check.py:537` (`run`): goes on to `_live_seen`, which refuses before the clone is made.
- `agents/watcher_dispatch.py:543`: only chooses the words after a refusal. In this state it now says "the live model stays". In every other state both do what they did before.

## The two other tests

- A live model that ends exactly at the first held-back draw is compared: `:1488`.
- The live network's vote gets `--allow-gpu` like the new one's: `:2229`, in the test that runs the real vote program on the CPU.

## Planted faults: 3 of 3 turn their test red

| Fault | Result |
|---|---|
| A missing record counts as no live model again | 5 of 5 cases of `:1471` red |
| `end >= first` in place of `end > first` (fault 4) | `:1488` red |
| `--allow-gpu` for the new model only (fault 12) | the test with `:2229` red |

The program was put back after each one and checked by its sum.

## What I ran

One test file at a time, two threads, no training, no GPU, cupy kept out of all four files.

| File | Result | Highest memory |
|---|---|---|
| `test_retrain_histories.py` | 234 passed | 580 MB |
| `test_retrain_swap.py` | 64 passed | 528 MB |
| `test_watcher_trigger_approval.py` | 248 passed | 94 MB |
| `test_why_report_flags.py` | 32 passed | 102 MB |

**Fixed paths:** none of the four names `/home/michael/distributed_prng_analysis`. The dataset, pointer, ledger and seal names lie in pytest's folder (`test_retrain_histories.py:29`, `:1212`, `test_watcher_trigger_approval.py:22`). In `test_why_report_flags.py`, `daily3.json` and "ledger" stand only inside quoted program text (`:1189`, `:2037`).

**Not run:** real Steps 3, 5 and 6, the real clone program, a vote on a GPU, any other test file.

## Limits

- While the record is missing, each new request is refused and told again. Step 5 by hand on the rows that are there makes the folder whole.
- The state is looked at when the retrain starts. A model file without a record that appears during the training of a first model is not looked for.
- GAP 1, GAP 2, NIT 2 and NIT 3 of the attack are not touched, as the brief says.
- Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## What forbids "on"

The same as for item 26 (`READY_l177a.md`): the owner's landing and the connection of the practice loop. **The run that turns it on** is the second practice run, with the owner's yes, in its own workspace.

## For the lead

`delta_l186a.diff` goes on top of `package_l177a.diff`: 8 lines added and 4 removed in `agents/retrain_check.py`, 29 added and 1 removed in the test file. Applied to the two files as `package_l177a.diff` leaves them, it gives exactly the files here. The worktree still holds both packages and this change, not staged and not committed.
