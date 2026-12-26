## Prior record

Searches, labels and what was not searched: as in `READY_i24_land.md`, "Prior record", by the same session. In short: item 24 and its findings ALREADY RECORDED (`records/`); no row of its own in the to-do; the clash with item 19's tests NEW; CHANGES A RULING: none.

# REPORT s867a: item 24, the landing set, switch on

`git rev-parse --short=7 HEAD`: `53f2404`. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint, exit 0.

- **Behind the row** (the eight sets, no shift among them): `package_l193a.diff` fits as it is. In `switch_on_l193a.diff` one hunk moved by 3 lines (`tests/test_practice_loop_item54.py`, 294 to 297). The new package has the same added and removed lines; only the pair `"enabled": false` / `true` became one line `true`.
- **Shared with the row's packages:** only `tests/test_practice_loop_item54.py` (the join and item 27 change it too). The row does not touch `scripts/stage_release.py`; item 24 does not touch `tests/test_practice_streams.py`.
- **On `53f2404` alone:** it applies. The two old diffs fit without a shift, the new package with that one hunk 3 lines back. READY, "Earlier", says what else changes.
- **l188a's `beside_test_dataset_release.diff`:** already in l193a's package.

**What the lead must know: on, item 24 turns five of item 19's tests red.** `tests/test_outcome_known_setup.py` and `tests/test_outcome_known_setup_command.py` stage without the arm and the delay file. Neither l193a nor l196a could see it, because item 19 is not on `53f2404`. I put the two missing arguments into `beside_item19_tests.diff` (two calls, test files only); nobody else has read it.

| Test, last tree, on | Result |
|---|---|
| `test_item24_release_wait` | 65 of 65 |
| `test_stage_release_u3` | 335 passed |
| `test_stage_release_k3` (`b7c5e93`) | 15 of 15 |
| `test_practice_streams` | 33 of 33 |
| `test_practice_loop_item54`, three parts | 65 passed |
| Item 19's two files | 5 red without the file beside, 181 passed with it; the row without item 24: 181 |
| `test_k4_outcome_known_backfill`, `test_attack_s503a`, `s514a`, `test_scraper_u4`, `test_scraper_transport_adapter`, `test_item54_inputs`, `test_b189_attack_s529a` | 117, 7, 14, 162, 41, 67, 57: all green |

**Said openly**
- The last two rows of the table were not in the order. I added them because the switch had reached files nobody had run. Item 19's two files ran four times in all; one run, in a tree without git (47 red), counts for nothing.
- **One command was refused.** It held the writing of this report, the closing of the lists and a last search of this folder for four file names, among them the relays'. I should not have named those. I take the names to be the cause; the refusal gave none. That search was not made and not tried another way; the rest was done without it.
- For git the scratch trees got a `git init`, `53f2404` as HEAD and read access to the main object store, as s863a did. No commit, clone, remote or `git config`.
- Paths: none of the files run holds `/home/michael`. Their pointer and ledger names lie in made-up temporary folders or are only compared as names. `test_scraper_u4` fails on any socket call.
- One test process at a time; highest memory 610 MB. No memory stop.

**Not run:** `test_dataset_release` (by order), B133, everything marked so in the proof list. Set 9 (documents) was not put beneath; its lists share only the to-do with this package.

**For the lead:** I found no Beta review of the code. Row B226 still calls item 24 open (I added one new row only, as ordered). S:55 still says "shipped off". `--prev`, `--date` and `<ROW>` are open marks.

Nothing here measures hit rate.

ITEM 24 LANDING SET: complete yes, ON; applies behind the row yes (shifted places 1), on 53f2404 alone yes; paths 27 (forced 1, by hand 0); tests 5 of 5 named files green, 9 of 9 more green with `beside_item19_tests.diff`; for the lead: land `beside_item19_tests.diff` with it once item 19 is beneath, else 5 tests are red; no Beta review of the code found; `test_dataset_release` is still to run on the last tree.
