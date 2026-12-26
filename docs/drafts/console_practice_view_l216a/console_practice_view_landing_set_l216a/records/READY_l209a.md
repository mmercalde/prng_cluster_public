# READY: the 000-999 map and the layer inspector take the finished practice records (row B111)

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, with `package_i26_land`, `package_join_land`, `package_i27_land`, `package_attribution_land` and then `package_l207a` applied.
Proof and scratch folders: none left (`/tmp/l209a_scratch`, removed). The demo cache in this folder stays until the landing.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/l209a_inputs`: no difference.

## Prior record

- **Searches** (this worktree): `grep -n -i "landscape|heat map|heatmap|value.ordering|full_vote|layer inspector"` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`; `grep -rlis "landscape|value-ordering|layer inspector"` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange` (three hits, by file name only, not opened: two Step 2 ruling requests and `PROPOSAL_S145_R1`); rows B110, B111, B112, B118 (their first lines); `READY_l207a.md`. The searches in `docs/` were run after the build, not before it.
- **Labels.** Map, layer inspector and ranking program: ALREADY RECORDED (B110, B111; `scripts/diagnostics/e2e_vote_harness.py:91`, TODO-E2E-V12). "Not yet calibrated": ALREADY RECORDED (B118). Connecting them to finished practice draws: NEW, by the owner's "yes" of 8:55 PM as the brief quotes it. CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, VM101, SER8, the private repository.

## What TFM can do now that it could not

On `/training`, for a practice run, you choose a finished draw and see all 1,000 numbers by rank, with the sealed pool of 20, 100 or 300 outlined. A tapped number shows its rank, votes, raw score where saved, its pools, and whether it was drawn. Below it you choose a training and look inside its neural net, layer by layer. Before, both displays had only an invented example or the older records.

I = `observation_console/ingest/import_practice.py`, S = `observation_console/serve.py`, J = `observation_console/static/app.js`, T = `tests/test_console_map_practice.py`.

| Point | Where | Test in T |
|---|---|---|
| 1. A record only for a draw that is released and whose sealed pools all have a grade; an open draw is only named, with its reason | I `sealed_draws`, `draw_records` | `test_a_draw_that_is_not_released_never_appears` |
| 1. The drawn number must agree with the draw's own grades | I `draw_records` | `test_a_drawn_number_that_contradicts_the_grade_is_named` |
| 1. The cache's limits hold; what has no room is named | I `experiment` | `test_the_cache_limit_holds` |
| 2. The ranking, by the existing program, on the processor, only with `--rankings`; files are found by the sums that the sealed record names | I `rankings` | `test_the_ranking_equals_the_sealed_pools_and_only_the_flag_makes_it`, `test_files_with_other_sums_are_not_used` |
| 2. A ranking that differs from a sealed pool is refused with its reason; the sealed pool is still shown | I `checked` | `test_a_ranking_that_differs_from_the_sealed_pool_is_refused` |
| 3. The outline comes from the sealed pool; the server also refuses a ranking that contradicts it | S `_practice_landscape` | `test_membership_comes_from_the_sealed_pool` |
| 3. The page: draw, pool size, tapped number; no "probability" in it | J `practiceMap`, `practiceDraws` | `test_the_page` |
| 4. Layers and weight statistics of each training's neural net, also where another family won; which model is live; what is not saved | I `net_record`, J `practiceNets` | `test_the_net_of_a_training_and_what_is_not_saved` |

`heatMap()`, `_summarise_q1_landscape`, `o2RenderArchitectureSnapshot`, `nn_topology`, `extract_step5.py`, `o2_validate.py` and the ranking program are used without a changed line. The invented map on the first page keeps its place and now says "Demonstration with invented numbers". The production side is untouched: totals only. l207a's list of draws now goes through the same chooser as the two new ones.

## The twelve copied cycles

- **The ranking equals the sealed pools for 12 of 12.** The copied ledger holds 153 sealed draws. For 148 of them a list of draws was in the copy, and **148 of 148 agree**, vote for vote, for 20, 100 and 300, over all three models (neural net, CatBoost, neural net). The other 5 show the sealed pool only: their list of draws was not copied.
- The run was made with a card and the reconstruction on the processor; no difference appeared.
- The copy holds no compare summaries of the trainings, so I filled them in for the demo (`probes/mk.py`: exit code 0, and as winner the family that went live). Everything else in it is the copy.

**Found on the way.** Step 6 is told on its command line to use each survivor's own skip (`survivor_source: scored`); the ranking program takes that only from its settings file. In tonight's copy every skip is 0, so it made no difference. In a run with other skips every ranking would have been refused. The importer now hands on the rule that the sealed record names; the test uses skips 0 to 3.

## Size, time, memory

| What | Measured |
|---|---|
| One draw's record | 7.9 KB on average, 8.2 KB at most: **about 2.4 MB for 300 draws** (computed from 153) |
| One neural net's record | about 14 KB |
| Beside l207a's 41.5 MB for 300 cycles | fits into the 100 MB; 300 more files of the 5,000 |
| One ranking alone | 3.4 s, 0.48 GB, with loading |
| 148 rankings in one import | 108 s, 0.60 GB: about 0.7 s each, so about 4 minutes for 300 (computed) |
| An import without rankings | 3 s |

**The one command for a whole finished run, on VM101**, after the run has ended (in the runbook, part 1). It reads the run only; one process, one thread, lowest priority, no card:

```
cd ~/distributed_prng_analysis && . ~/venvs/torch/bin/activate && env -u TFM_O2_BUILD_DIR OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B observation_console/ingest/import_practice.py --rankings
```

Times were measured on this machine, not on VM101.

## Look at it in a browser

From the repository root with this package applied, then open `http://127.0.0.1:7690/training` (Ctrl-C ends it):

```
python3 -B observation_console/serve.py --port 7690 --cache docs/drafts/console_map_practice_l209a/demo_cache
```

I did not see it in a browser: this machine has no Chrome on the PATH. The page was run in node, and the server answered over HTTP for a draw, a net and the page.

## Tests run (one file at a time, two threads)

| File | Result |
|---|---|
| `tests/test_console_map_practice.py` (new) | 9 passed |
| `tests/test_console_attribution_view.py` | 12 passed |
| `tests/test_console_o2_practice.py` | 17 passed |
| `tests/test_console_o2_view.py` | 65 passed, 2 skipped (no Chrome) |
| `tests/test_observation_console_o1.py` | 51 passed, 6 skipped (no Chrome) |
| `tests/test_console_o2_serve.py` | 88 passed |
| `tests/test_console_o2_cache_swap.py` | 25 passed (116 s) |
| `tests/test_console_o2_ingest.py` | 69 passed |

Highest memory 0.60 GB. No program line changed after these runs. Node must be on the PATH (`~/.local/bin`), and `PYTHONPATH=.:tests`.
Fixed paths: none of these files names `/home/michael/distributed_prng_analysis`. In the new test the `daily3`, ledger and seal names lie under its own temporary folder (`LISTS`, `SEALED`; `mkdtemp` in `tests/test_console_o2_practice.py`).
Not run: the other console suites (trust, metric receivers, split seed), `test_e2e_vote_harness`, items 45 and 47, any training, card or real Step 6.
One departure from the brief: for the HTTP look I started the console server with `&` and ended it by its own process id a few seconds later. No test ran that way.

## Limits

| Limit | Where |
|---|---|
| Votes and ranks beyond 300 have no sealed record to compare with. They come from the same run of the program whose first 300 votes agree | I `rankings` |
| Rank orders numbers by the first survivor that names them. Numbers that no survivor names (about a third) share the last place | S `_practice_landscape` |
| Raw scores exist for the first 20 votes only; other numbers read "not recorded" | the run saves no more |
| The ranking runs with the code of the checkout, not the commit that sealed the draw. The comparison with the sealed pool is the check; the programs' sums are in the record | I `rankings` |
| A pool ended without hit or miss (for example no pool given) leaves its draw out, with that reason | I `sealed_draws` |
| Activations, gradients for each epoch and weights during training are not saved by a run: "not recorded" | J `practiceNets` |

## What forbids "on", and what turns it on

No switch. After the landing, the next import of tonight's run (runbook part 1) brings its released draws and finished nets; the command above, once that run has ended, adds the rankings. Then the copy (part 2) and, on SER8, one new start of the server.

## Landing

After the five packages above. `git apply --check -v package_l209a.diff`, then `git apply`. 7 paths, one new (`tests/test_console_map_practice.py`); tried on the seven files at that state: no shift. Nothing is needed by force. `extract_step5.py` and `o2_validate.py` are not in it, so the training-curves package meets no change of mine there. No attack agent has read this yet.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
