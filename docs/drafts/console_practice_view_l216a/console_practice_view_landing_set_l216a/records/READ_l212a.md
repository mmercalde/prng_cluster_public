# READ l212a: the console's view of the attribution records (rows B111, B112)

**Verdict: it can land. BREAK 0, GAP 4, NIT 8.** What the page prints is what the record files hold. Nothing unfinished, damaged or of another cycle was shown. Nothing is written into a run. The gaps are rare cases and two missing tests; none makes a figure on the page wrong.

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, with the four stack packages and then `package_l207a.diff`; all five applied with no shift. `sha256sum -c` of the inputs: all fit.
Proof and scratch folders: none left (see the end).

## Prior record

- **Searches** (this worktree, c6ed5ce): `grep -n -i attribution` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; `grep -rlis attribution` over `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange` (file names only); `observation console` in `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`; `100 MB` in the O2 contract and in `m1_console_landing_set_s868a`.
- **Found:** the need, `CHAT_BETA_MESSAGES_20261224.md:1170` and `TODO_CONSOLIDATED.md:224`; rows B8, B111, B112 (`:362`, `:466`, `:467`); the 100 MB rule, `O2_OBSERVATION_CONTRACT_v1_20261208.md:103`.
- **Labels.** The need, the import and the 100 MB: ALREADY RECORDED. That a third long run does not fit: ALREADY RECORDED (`READY_l207a.md`, Size). G1 to G4 and N1 to N8: NEW, as far as these searches go. CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, SER8, the private repository.

## What TFM can now do

I = `observation_console/ingest/import_practice.py`, S = `observation_console/serve.py`, J = `observation_console/static/app.js`, T = `tests/test_console_attribution_view.py`.

| What | Where | Test |
|---|---|---|
| Takes a cycle's finished record into the console's cache, only if its sums fit | I:406 `attribution` | T `test_a_finished_record_is_kept...`, `test_a_record_that_does_not_fit...` |
| Gives one record when its draw is chosen, checked against its fingerprint | S:929 `practice_attribution` | T `test_the_route_answers_over_http`, `test_a_record_changed_after...` |
| Shows model, ranks, seeds, signed shares, inputs, hits against misses | J:3916 `practiceExplained`, J:3894 `practiceCompared` | T `test_the_page_shows_a_chosen_draw` |
| Says per cycle why there is no record | I:451 `without_attribution` | T `test_what_is_missing_is_named` |

## The six questions

1. **Is what the page says true? Yes.** I played two runs of 8 cycles with `test_loop_attribution.py`'s helpers and my own numbers: 347 survivors, 89 inputs; a neural net with random weights, and a LightGBM model that I wrote by hand (12 small trees, no training). My program reads the page's text and the raw files of 3 cycles per run: rank, seed, the ten largest shares with sign, the order of the inputs, model name and sum, hits against misses. The shares were worked out again from LL-8's own table. **67,784 checks, 0 wrong**, among them 20,820 shares. Hits against misses: only 20 rows, all from the neural net; the tree run had too few hits to compare. For this I lowered LL-8's minimum of draws from 10 to 1 in the made-up copy.
2. **Can something unfinished or wrong appear? No record can.** Tried: a record being written, a changed byte in two different files, a record of another cycle, a draw without a grade, a stopped cycle, the model exchanged after the seal. Each was left out and named, or shown with the model that made it. One *reason* can be false (G2).
3. **Is a run written to? No.** 98 files opened, all for reading; no lock; every file the same afterwards (content and times). 12 imports beside a thread that kept moving records in and out: 5 records caught, all whole, and the writer had no error.
4. **Is missing named? Yes.** No empty table, no zero. For a run without these records, `first.json` and the retrain records are the same byte for byte as with c6ed5ce, and the page differs only by the new heading and its "not recorded" line. The code that reads the 44 older records is not changed (read, not run on them).
5. **Words.** No sentence calls a share a cause or a score a probability. The page says: "It does not say why a number was drawn or why a pool hit."
6. **Size.** Three runs of 300 cycles: the first two are shown whole. Of the third, at most about 127 of 300 cycles fit (worked out from 138,435 bytes per cycle); the newest draws are the ones left out. Its trainings, retrains and pools still show. The person sees "no room left in the console's cache (at most 104857600 bytes and 5000 files)" with the count and the first and last draw. Tried with a small limit: 8, 8 and 2 of 8 records.

## Findings

| | What | Where | Run that shows it | In an ordinary week | Smallest correction |
|---|---|---|---|---|---|
| **G1 GAP** | One record with a value that is not a number stops the **whole** import: nothing new is written for any run, and the message names no file | I:515 | `wrong_and_missing.py` 2h | Very unlikely: with LL-8's minimum of 10 draws I know no way to such a value | Treat that error like the others: leave this record out, by name |
| **G2 GAP** | A cycle that stopped **after** a seal (`partial_seal`, `readback_mismatch`) is said to have "sealed no pool" | I:458; `agents/watcher_loop.py:1845`, `:1919`, `:1922` | 2a, cycle 5 | Rare; the loop has stopped then, and a person is looking at exactly this | Say "the cycle did not end with a sealed pool that was read back", with state and reason |
| **G3 GAP** | Once the cache is full, later trainings and retrains still come in and can pass the 100 MB. Then the server leaves out records (in my run also two runs' `progress.json`), and by its code the copy to SER8 stops with "cache ... bytes over limit" (`cache_swap.sh:61`, read, not run). Nothing says how to make room; taking a run off the list does not free any | I:43, I:517-520, I:678; the runbook | 6, last line | Not this week. It needs three long runs and then some 4 MB of further trainings | One line in the runbook on how to make room, and a line at the import when the total is over the limit |
| **G4 GAP** | Two of my four planted faults pass the package's tests (below) | T | `plant.sh` | - | Two assertions: the last column's figure; the sentence for a report being written |
| N1 NIT | No room is shown as "**not recorded** for ...: no room left", but the run did record it | J:3945 `practiceAttribution` | 6 | From the third long run | "not taken into the console" |
| N2 NIT | A share under 0.005 % shows as "0.0%" without a sign; the page's own "under 0.1" is missed, because the import rounds it to 0 | I:436 | 4 | Possible with trees | Keep more digits |
| N3 NIT | "Same for all survivors: yes" is set for every `global_` input by its name, also if it differs. In the builder's fixture these inputs have 102 different values and are marked "yes" | I:434 | fixture's report, `distinct_values` | Real `global_` inputs should be the same for all, so no effect expected | Use LL-8's `distinct_values` |
| N4 NIT | A cycle that sealed an abstention is told as "its report failed, was cut or was never started" | I:463 | 2a, cycle 6 | Rare | Name the state |
| N5 NIT | Hits against misses shows the ten largest differences of about 80 inputs, each with a 95% interval, and does not say that they are the largest of many. LL-8's own note on this is left out | J:3894 `practiceCompared` | read | Each time there are enough hits | "the ten largest of N inputs; some intervals leave out 0 by luck" |
| N6 NIT | A run described without a workspace is told as "this run has no cycle yet" | J:3945 `practiceAttribution` | 4 | Not with today's list | Name the missing workspace |
| N7 NIT | A source damaged after its import is not reported at the next import. The page rightly keeps the first copy | I:515-519 | 2g | Rare | One line at the import |
| N8 NIT | Two sealed cycles for one draw would have the same label in the list. I did not find that the loop can make this | J:3945 `practiceAttribution` | 2d | Not seen | Add the cycle's number if a draw comes twice |

## Planted faults: 2 of 4 caught

| Fault | Result |
|---|---|
| P1 the pool is labelled with the draw just graded | caught, 4 tests |
| P2 the context file's sum is not compared | caught, 1 test |
| P3 the column "of it from the ranking alone" shows the other part | **not caught** (my own comparison covers this column: right in the package) |
| P4 a report still being written is called failed | **not caught** (right in the package, 2a cycle 8) |

## Tests and probes run (one at a time, two threads; highest memory 0.6 GB)

| File | Result |
|---|---|
| `tests/test_console_attribution_view.py` | 12 passed |
| `tests/test_console_o2_practice.py` | 17 passed |
| `tests/test_console_o2_serve.py` | 88 passed |
| `probes/make_runs.py`, once per family | 1 passed each; all 16 records "written" |
| `probes/true_figures.py`, `wrong_and_missing.py`, `as_before.py`, `plant.sh` | output beside them |

Fixed paths: in the test files run, no `/home/michael/distributed_prng_analysis`; the one ledger or pointer path is `tests/test_console_o2_practice.py:86-87`, below `mkdtemp` (`:45`). My runs use `tests/test_practice_loop_item54.py`, whose pointer and ledger files lie below `tmp_path` (`:53`, `:1575`).

## Not run, and limits

- Not run: `test_loop_attribution.py` itself (only its helpers), the other console suites, a browser, the copy to SER8, items 45 and 47, any training, card or real Step 6.
- My tree was a plain folder, so git was replaced by a stand-in in `make_runs.py`; Steps 3, 5 and 6 are the helpers' stand-ins.
- One tree family only (LightGBM); XGBoost and CatBoost were not tried.
- That a retrained model is found by its sum among the retrains was read in the code, not played.
- The size of a real training record was not measured; the time until G3 matters is therefore an estimate.
- Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

Removed at the end, all made by me: `/tmp/l212a_tree`, `/tmp/l212a_runs`, `/tmp/l212a_s`, `/tmp/l212a_pt` and my `/tmp/l212a_*` logs.

ATTRIBUTION IN THE CONSOLE, THE READ: BREAK 0, GAP 4, NIT 8; figures true yes; unfinished or wrong can appear no; a run is written to no; can land yes; planted faults caught 2 of 4
