# READY s849a: item 19, the set-up command refuses three more traces of an old seal

## Prior record

Searches run (worktree at `534cc49`):
- `grep -n "B176\|B234" docs/TODO_CONSOLIDATED.md`
- `git grep -l` for `outcome_known_setup`, `ITEM19`, `partial_seal` and `seal_shown_by` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts`. File names only, first 12 per term; the files found were not opened.
- `grep -rn` for the notice codes over `*.py`; the writers read at their lines (`utils/owner_notice.py`, `utils/scraper_guards.py`, `daily3_scraper.py`, `agents/watcher_loop.py`).

| Item | Label |
| --- | --- |
| The set-up command and its rule "refuse if any other sign of a seal exists" | ALREADY RECORDED, row B176 (`docs/TODO_CONSOLIDATED.md:513`) |
| The three missed traces | ALREADY RECORDED, X-M1-ITEM19B R1, Q1 |
| How an early K4 notice is told apart; the header rule for `pre_seal.json` | NEW, both below |

Nothing here changes a ruling. Not searched: the host, ser8, the private repository, `logs/`, any real stream file. The ruling of 12-25 2:17 PM is known only from the brief.

Base: `534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46`. Input check: `SHA256SUMS_lead` OK. `package_ma19.diff` applied with no refit.

## What the command can do now

It refuses a stream that was once sealed even when the seal files are gone and only one of these traces is left. Lines are in `scripts/outcome_known_setup.py`; tests are in `tests/test_outcome_known_setup_command.py`.

| Point | Refused | Still accepted (control) | Line | Test |
| --- | --- | --- | --- | --- |
| 1. Notices | `seal_shown_by` or `seal_shown_keys` filled in; `ERROR_FIRST_SEAL_UNKNOWN`; `ERROR_BACKLOG_STATE_UNKNOWN` with a fault other than `MISSING`; `RESOLVED` of `SEAL_FILE_NOT_OPEN` | the backlog notice with fault `MISSING` that names no seal; `RESOLVED` of the floor log | 207-213 | `:452`, 7 cases |
| 2. Cycles | reason `partial_seal` or `readback_mismatch`; a `pre_seal.json` whose ledger or receipts byte count is not 0 or 93, or is unreadable | `interrupted` with no `pre_seal.json`, with 0 bytes, or with the header alone | 115-123 | `:491`, 7 cases |
| 3. Scraper run reports | a mark of either seal file that remembers more than the rule allows; a file that was there but has no mark | no seal file; ledger with its header alone | 143-148, 195 | `:515`, 6 cases |

**Early K4: refused by what the notice says, not by the code alone.** The two can be told apart. A backlog notice has a `fault` and two seal fields. Files only missing gives `MISSING` with both seal fields empty, and that is accepted. `BAD_LINES` or `CANNOT_OPEN` says a file was there, so it is refused. K4 today only prints a preview and writes no notice. I ran the real K4 with `--write` on an empty made-up folder: it exited 2 and wrote nothing. Setup then exited 0, and the repeat said "already done".

**Two choices to check.**
- `pre_seal.json`: `_check_seal_marks` allows 93 bytes for the ledger but only 0 for the receipts file. I allow 0 or 93 for both, because the brief says a header alone is not a seal and setup writes the header into both files. A receipt line is much longer than 93 bytes, so none is missed.
- Run reports go through `_check_seal_marks` itself. A report has no `uncompared` field, so for a report without a mark, only state `ABSENT` counts as "no file".

## Tests

Each file ran alone in a `git archive HEAD` tree under `/tmp` with the package files copied in. The three files have no fixed path into the repository or the home folder; all their stream files are in made-up temporary folders. Highest peak: 85 MB.

| Run | Result |
| --- | --- |
| Red: new tests, ma19 command | 12 failed (every refusal case), 79 passed |
| `test_outcome_known_setup_command.py` | 91 passed |
| `test_outcome_known_setup.py` | 90 passed |
| `test_k4_outcome_known_backfill.py` | 117 passed |

In the first green run two report cases failed because my test data had no line end, and the scraper counts closed lines only. I corrected the data, not the command, and ran red and green again. The table shows those runs.

## The review's other points (nothing built)

| Point | Answer |
| --- | --- |
| Q1: a mark's line count, empty-file sha256, `not_open` and outbox are not checked | True. Limit: same rule as the scraper's own `_mark_held_lines` |
| Q1: plain Step 6 output names no pool | True. Limit: accepted and printed as old output |
| Q5: the old-output list is not in the completion record | True. Limit: it is printed only |
| Finding 1: the request's prior record left out the file-hash rule | Not checked; the request was not in my inputs |
| Finding 5: the state reader is loaded as a second module | True. Limit: done on purpose so that K4 runs without numpy |
| Finding 6: `git rev-parse` also runs on a resume | True. Limit: a resume needs a working git checkout |
| Finding 7: the mark test takes its answer from `backlog_closed` | True. Limit of that test; the new tests have fixed answers |
| Finding 8: the old-output test uses a two-key file and does not check the set-up files | True. Limit of that test |
| Finding 9: the kill test does not check the look's text or the final headers | True of the test. Limit; the command itself validates before it says "done" |
| Finding 10: the no-site-packages test covers two paths only | True. Limit of that test |

## Limits

- About 24 lines added to the command, not 12.
- `data/dataset_staging/dry_runs/` is not looked at, for marks or reports.
- An unfinished last line in a seal file is not in the scraper's mark, so a report of it alone reads as empty.
- After setup, a scraper mark or report of the header-only receipts file (93 bytes) makes a repeat look refuse instead of saying "already done". Marks already did this in ma19; reports now do too.
- GAP-1, 2, 3, 5 and 6 of `READY_ma19.md` stand.
- No independent attack has read this delta.

## What turns it on

There is no switch. After landing, the owner runs the look and then `--write` once on VM101, before the first stage: `docs/drafts/m1_item19_setup_20261224/ACTIVATION.md`.

## Landing

- On clean `534cc49`: `git apply package_s849a.diff` (the whole, 7 paths). This is the one to land.
- On a tree that already has `package_ma19.diff`: `git apply delta_since_ma19.diff` (2 paths). Never both.
- Checked: both ways give identical trees.

```
141c37d532a9f3d274c78fef16026cd1e969f0681bf533d37e78f0862a9cd55d  docs/drafts/m1_item19_setup_20261224/ACTIVATION.md
dd3373ff09c8256b31b35d3c2ee2ff0a12df449d4920bed3533b5ae2176c7c72  scripts/outcome_known_backfill.py
288315f3d74d85f1967a78c065d87ae32b75c9929a91a6463ea30fcddb59cb1a  scripts/outcome_known_setup.py
571aa16c56086f4ee2bf9d0c808374699efe3ea7b8ced57e3e42751d431688c3  tests/test_k4_outcome_known_backfill.py
aa7c42665ce17867dbe06db5ae1cbd113e982d77a8ac47bc55d7da1538342747  tests/test_outcome_known_setup.py
4fe873f7eaaf8bd8d2f982e401ed9e0437fb97b80b8beb53c9f441f12d9e2088  tests/test_outcome_known_setup_command.py
710655ba3a5c0f6fb767a7c5c4db2ae9d94e0d1b65a69b4f722b758b5e407f20  utils/outcome_known_setup_state.py
```

Proof and scratch folders: none left; the trees, logs and probe folder under `/tmp/s849a.*` are removed. pytest's own temporary folders under `/tmp/pytest-of-michael` were left, because other jobs share that place.

ITEM 19: three traces refused yes; first use after an early K4 still works yes; named suites green yes
