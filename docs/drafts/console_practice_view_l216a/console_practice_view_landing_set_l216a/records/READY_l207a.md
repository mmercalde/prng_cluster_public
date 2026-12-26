# READY: the console shows what the model of each practice cycle leaned on

Base: c6ed5ce (full sha in the last section), with `package_i26_land`, `package_join_land`, `package_i27_land` and `package_attribution_land` applied in that order.
Proof and scratch folders: none left (`/tmp/l207a_scratch`, removed). The demo cache in this folder stays until the landing.

## Prior record

- **Searches** (this worktree): `grep -n -i attribution` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md`, `docs/drafts/m1_console_landing_set_s868a/*.md`; `grep -rlis attribution` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange`; rows B8, B111, B112. For the last group I looked at the file names only, apart from the owner's conditions (`docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1165-1171`).
- **Labels.** The need (condition 5: "Make the completed records available to the existing Scientific Observation Console"): ALREADY RECORDED, there and in `READY_attribution_land.md`. Import and page for practice runs: ALREADY RECORDED (B111, `m1_console_landing_set_s868a`). Taking and showing the attribution record: NEW. CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, VM101, SER8, the private repository.

## What TFM can do now that it could not

On `/training`, in a practice experiment's part, you choose a draw and see which model made its pool, every survivor with rank, seed and its ten largest signed shares, all inputs in order, and LL-8's hits against misses. Before, these records lay in the run's folders and nothing showed them.

I = `observation_console/ingest/import_practice.py`, S = `observation_console/serve.py`, J = `observation_console/static/app.js`, T = `tests/test_console_attribution_view.py`.

| Point | Where | Test in T |
|---|---|---|
| 1. Finished records only: every sum in `record.json` must fit, the record must name this cycle, and its cycle and context files must be the ones it was made from. Otherwise it is named, not taken | I `attribution` | `test_a_record_that_does_not_fit_is_not_taken_and_is_named` (9 ways) |
| 1. Nothing is written into a run | I `Source` (as before) | `test_a_finished_record_is_kept_as_the_cycle_wrote_it` |
| 1. The cache's 100 MB and 5,000 files hold; what has no room is left out by name | I `run`, `give` | `test_the_cache_limit_holds_and_names_what_it_leaves_out` |
| 2. The page, for a chosen draw. A record is read, and checked against its fingerprint, only when its draw is chosen | S `practice_attribution`, J `practiceAttribution`, `practiceExplained` | `test_the_page_shows_a_chosen_draw`, `test_another_draw_can_be_chosen_...`, `test_a_record_changed_after_the_import_is_not_shown` |
| 2. The model is named by the training that made it, by its file's checksum | J `practiceModelFrom` | `test_the_model_is_named_by_the_training_that_made_it` |
| 3. What is missing is "not recorded" with its reason; no empty table, no zero | I `without_attribution`, J `practiceAttribution` | `test_what_is_missing_is_named`, `test_an_import_from_before_says_so` |
| The route over HTTP | S `do_GET` | `test_the_route_answers_over_http` |
| The copy to SER8 takes the records without a change | `copy_to_ser8.sh` (unchanged) | class `Copied` |

The page says under the shares: "This describes how the model ranked. It does not say why a number was drawn or why a pool hit." Inputs that are the same for all survivors are marked, because they cannot order them.

## Size

Measured with `probes/size.py`: 300 cycles, 1,100 survivors, 89 inputs, made-up numbers. **41.5 MB for 300 cycles** (138,435 bytes for one), one file per cycle. Two such runs fit into the 100 MB, a third does not. Import: 12 s, 0.4 GB. The page's first answer stays small (0.12 MB); one chosen draw is 0.27 MB.

## Today's experiment (`now/`, imported once, copy unchanged afterwards)

It has no such records. The page now says, between the pools and the first training:

> What the model leaned on, draw by draw
> not recorded for 51 of 52 cycles (pool for 2024-07-20 midday as the first, 2024-08-14 midday as the last): no cycle of this run left such a record, and its settings file is not here to say whether they were on.
> not recorded for 1 of 52 cycles (pool for 2024-08-14 evening): the cycle has not ended (as of this import).

The whole page text: `now_page_text.txt`. The same copy imported with the program of `c6ed5ce`: `first.json` is the same byte for byte, and the page's text differs only in these lines, the import time and the list's fingerprint. `progress.json` has the new list of cycles. In the real run the settings file is there, so the reason will name the setting. The live model's checksum there is the one of the first training's neural net, so that name will be found.

The 44 older records are not opened by the import, and the code that reads them is unchanged.

## Look at it in a browser

From the repository root with this package applied, then open `http://127.0.0.1:7690/training` (all made up; Ctrl-C ends it):

```
python3 -B observation_console/serve.py --port 7690 --cache docs/drafts/ch14_attribution_view_l207a/demo_cache
```

I did not see it in a browser: this machine has no Chrome on the PATH. The page was run in node, as the console's tests do.

## Tests run (one file at a time, two threads)

| File | Result |
|---|---|
| `tests/test_console_attribution_view.py` (new) | 12 passed |
| `tests/test_console_o2_practice.py` | 17 passed |
| `tests/test_console_o2_view.py` | 65 passed, 2 skipped (no Chrome) |
| `tests/test_observation_console_o1.py` | 51 passed, 6 skipped (no Chrome). It failed once before: the importer named numpy in a plain import; it now loads it the way `extract_step5.py` does |
| `tests/test_console_o2_serve.py` | 88 passed |
| `tests/test_console_o2_cache_swap.py` | 25 passed (118 s) |
| `tests/test_loop_attribution.py` (`PYTHONPATH=.:tests`) | 1 passed |

Highest memory 0.63 GB. Node must be on the PATH (`~/.local/bin`), or the page tests are skipped. View, serve, cache-swap and loop attribution ran before that one-line numpy change in the importer; the first, second and fourth ran after it.

Fixed paths: in the files run, `daily3`, pointer, ledger and seal names sit under the test's own temporary folder (`tests/test_loop_attribution.py:117` `tmp_path`; `tests/test_console_o2_practice.py:56` `mkdtemp`, which T uses too). No `/home/michael/distributed_prng_analysis` path is opened.
Not run: the other console suites (ingest, trust, metric receivers, split seed), items 45 and 47, any training, card or real Step 6.

## Limits

| Limit | Where |
|---|---|
| Records are of one made-up net with random weights and 102 survivors; no tree model and no real cycle was tried | fixture |
| A failed report and a cut one look the same: the cycle keeps no reason, only the loop's output has it. The page says so | I `without_attribution` |
| "Hits against misses" covers all graded draws of that model, not the chosen draw. LL-8 needs at least 10 draws with a hit and 10 without per session and pool size; before that the page says "too few to compare". It keeps the ten largest differences | I `hits_and_misses` |
| Shares are kept to 0.01 of a percent, ten per survivor; the full table stays in the run | I `attribution` |
| Settings are read as they are at the import; a run whose switch was changed midway gets today's reason for its older cycles | I `attributions` |
| `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md:128` does not name the new route; that file was not mine to change | |

## What forbids "on", and what turns it on

Nothing in this package is switched. It shows something from the first practice run set up from a commit that holds the attribution package (`loop_attribution: practice`), after the next import (runbook part 1) and copy (part 2). On SER8 the server must be started anew once, for the new route. Today's run stays "not recorded".

## Landing

After the four packages of the stack. `git apply --check -v package_l207a.diff`, then `git apply`. 7 paths; tried on a tree of `c6ed5ce` with the stack: no shift. **By force: `tests/fixtures/practice_attribution_l207a.zip`** (180 KB; `.gitignore:99` ignores `*.zip`). Three helper lines in `tests/test_console_o2_view.py` lets a test choose in any list. No attack agent has read this yet.

Base (full): c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
