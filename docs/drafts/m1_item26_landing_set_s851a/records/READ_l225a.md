# Read l225a: the retrain test's correction (l223a), inside M1 item 26

**Verdict: BREAK 0, GAP 1, NIT 1. It can land.** Every vote now stands at the draw that live play would give it to, for both models, in all 11 file orders I tried. The new demands refuse no right retrain that passed before. The one GAP is in the test, not in the program: it goes red by chance in about 1 of 13 runs.

Base: main `c6ed5ce` (first command). Input sums (`SHA256SUMS_lead`) and the set's own sums: no fault.

## Prior record

Searches in the worktree, on `c6ed5ce`:

- `grep -rln "l223a\|retrain_check"` over `docs/TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `PROJECT_FILE_CATALOG.md`, `docs/exchange`: no hit.
- `grep -rnlE "evening (first|before midday)|time_order_key" docs --include=*.md`: first 20 files listed; read at the hit only `docs/DAILY3_CONSUMER_CONTRACT_v1.md:410-425`.
- `grep -rn "combined_index\|vote index"` over the to-do list, rulings, proposals, leads and backlog: no hit.
- Read whole: `delta_l223a.diff`, `REPORT_l223a.md`, the set's READY, REPORT and HAND_LANDING.

| Item | Label |
|---|---|
| The file stores a date's evening before its midday | ALREADY RECORDED (`docs/DAILY3_CONSUMER_CONTRACT_v1.md`, invariant 3) |
| Votes were compared with the other session's draw; the correction | ALREADY RECORDED (`REPORT_l223a.md`, READY) |
| GAP 1 and NIT 1 below | NEW |

No ruling is changed. Not searched: ruling files in `logs/`, hosts, SER8 archives, the private repository.

## What TFM can do now

When WATCHER judges a retrain, the new and the live model are each judged on the draw their votes were made for (`agents/retrain_check.py:493-503`; test `tests/test_retrain_histories.py:2190`). Before, on a file that stores the evening first, all six held-back votes of my probe stood at another draw. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## 1. The correction: right

Probe `probes/probe_l225a.py`: the real vote program, a made-up net and its negative as the two models, 6 held-back draws, 2,000 survivors with skips 0 to 3 (the set's test has skip 0 only). Two answers of my own for each draw: Step 6's `PredictionGenerator` with the draws before it, picked by plain comparison without a sort; and the votes worked out by hand from the generator's formula, without project code. All equal.

| File order | Votes that moved to another draw, against the old check |
|---|---|
| Evening first | 6 of 6 |
| Midday first | 0 of 6 |
| Mixed, change inside the held-back draws: evening first, then midday first | 2 of 6 |
| The same, the other way round | 4 of 6 |
| Mixed, change outside: evening first, then midday first | 0 of 6 |
| The same, the other way round | 6 of 6 |
| Last date midday only | 6 of 7 (7 votes, 6 judged) |
| First date evening only | 6 of 6 |
| First date midday only | 6 of 6 |
| Missing dates and sessions outside the held-back draws | 6 of 6 |
| Missing dates and sessions also inside them | 4 of 6 |

## 2. Is a right retrain refused now that passed before? No

- **The 11 orders:** the old and the new check both let the real program's votes through.
- **A file that grew:** the same draws, then with a new midday, then with its evening stored before that midday. The last held-back draw is right each time and its votes are Step 6's.
- **An abstention on one draw** (a line in the real program's form, put in by hand): refused before and now, with the same words.
- **A model whose record forbids prediction:** the real program stops with code 2 and writes no votes; refused before and now.
- By reading: the program itself refuses to write anything but one line for each draw, in order (`scripts/diagnostics/e2e_vote_harness.py:1314-1318`), and takes date and session from file row t (`:794-799`). Both new demands are met by whatever it writes.

## 3. What else uses the votes or their order: all speak of the same draw

By reading, all in `agents/retrain_check.py` unless named:

- `held_back` (`:373`) gives the targets in time order and makes sure they are the end of the file, so the places from `first` on are the same draws in both orders.
- `run` looks up the votes and the outcome by date and session. `freeze_frame` gets all draws in time order and refuses a training draw inside the held-back ones; `compare_pools` refuses a pair out of the targets' order (`agents/retrain_swap.py`).
- `first_held_back` and `last_held_back` (`:616-617`) are the first and last target in time. The Observation Console shows these two as they are (`observation_console/ingest/import_practice.py:267`).
- `made_with_draws` counts rows from the file's start. It is a count, not a draw's name.

## 4. The test

**Is it Step 6's own answer? Yes.** `STEP6` (`tests/test_retrain_histories.py:2176`) runs `PredictionGenerator.generate_predictions` in a process of its own; which draws come before is written out in the test, without the project's sort key. The stand-in for the vote program writes place and label as the real one does.

### GAP 1: the test goes red by chance

- **Where:** `tests/test_retrain_histories.py:2273`, `live != votes`. The made-up net has unseeded random weights.
- **The run that shows it:** my first run of the whole file: 239 passed, 1 failed (`[midday first]`), on the same two files with which l223a had 240 passed.
- **Why:** some random nets give every survivor the same score. Their negative then ranks the same, and the two models vote alike. `probes/probe_red_rate.py`: 58 of 3,000 nets. That makes about 2% for one case and **7.5% for a run of the four**. Before l223a there was one case, so about 2%.
- **In an ordinary week:** nothing in operation. It costs a rerun in roughly every 13th proof run of this file.
- **Smallest correction, in words:** set a fixed seed (`torch.manual_seed(0)`) on the line before the net is made. Tried: 4 passed; taken out again. Until then a red at exactly this line is run again alone; a red at another line of the test is a real one.

### Planted faults: 3 of 4 caught

Run against the four cases, the seven checks of what was trained and voted, and the four comparisons.

| Fault in `_orderings` | Result |
|---|---|
| 1. Sort without the time key | caught, 8 red |
| 2. Label no longer compared with file row t | caught, 1 red |
| 3. Only the number of votes is checked, not their places | **not caught** |
| 4. The old mistake: the vote goes to its label | caught, 7 red |

### NIT 1: no test has a wrong place under a right label

- **Where:** `agents/retrain_check.py:496`; fault 3 above shows it.
- **In an ordinary week:** never. The label check still finds a missing, doubled or displaced line, and the vote program checks its own places.
- **Smallest correction, in words:** one more case in which one line has another `combined_index` and is otherwise unchanged.

## 5. The set

In `m1_item26_landing_set_s851a/`: this page is `records/READ_l225a.md`; `landing_list.txt`, `landing_paths.txt` (43 paths, 44 with PROOF_RECORD), READY (the review line and limit 18), REPORT, the commit message in HAND_LANDING and `SHA256SUMS` are brought to it. Package, proof list, `ref/` and to-do diff are unchanged, so the to-do list does not name this read.

On top of the package, in this order, all apply: join, item 27, item 19, item 4. `history/package_s876a.diff` applies behind the join and item 27.

## What ran

Two threads, one file at a time, CPU, highest peak 0.6 GB, nothing killed for memory.

| File | Result |
|---|---|
| `tests/test_retrain_histories.py` | 239 passed, 1 red (GAP 1) |
| `tests/test_retrain_swap.py` | 63 passed, 1 red: `test_step6_loads_cpu_fixture[None]`, no NVIDIA driver here; the proof list already names it |
| `probes/probe_l225a.py` | first run 23 passed, 1 red through a mistake in the probe itself (it looked for a vote file that is rightly not written); that one mended and one added, then 2 passed. All 25 green once |
| The four cases with join, item 27 and s876a on top | 4 passed |

Fixed paths: neither test file names the live folder. The `daily3` names are files the tests make under `tmp_path` (`tests/test_retrain_histories.py:49`, `:584`, `:1248`, `:1582`). My probes name none.

**Not run:** the other files of the proof list, the to-do landing check, the whole file with the later packages on top, the real clone program, real Steps 3 and 5, any training, any GPU job.

**Limits.** Small made-up files of 70 to 82 draws, 6 held back, one kind of made-up model. Steps 2 and 3 still read the draws in file order; that is recorded (contract, invariant 3), was not part of this read and was not looked at. `scripts/diagnostics/e2e_walk_forward.py` (item 29) was not read.

Trees and scratch: no tree besides the job's own worktree, which is back at `c6ed5ce` plus this folder. `/tmp/l225a_scratch` is removed. Nothing was staged or committed.
