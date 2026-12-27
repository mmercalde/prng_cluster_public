# Beta's findings A and B: what the frozen code does (by reading alone, lead, 2026-12-26, 11:35 to 11:38 PM; read separately by the advisor with the same result)

Lines are the frozen files'. SA = `utils/sequence_alignment.py`. Nothing was run for this page.

## A. `places_for` and a damaged marker
- The marker is asked for only when the rows carry no place (SA:214). Rows with whole places and a model record that names the rule pass, whatever the marker says (SA:213-220).
- **Callers:** Step 6, `prediction_generator.py:1455`; its own main asks the marker always, with places too (`:1465-1466`, `:2204`). The voting program, `scripts/diagnostics/e2e_vote_harness.py:1262`; started by the retrain for the live and the new model (`agents/retrain_check.py:646`, `:670`), by the console's import from main's folder (`observation_console/ingest/import_practice.py:689`) and by hand. The attribution, `scripts/diagnostics/loop_attribution.py:68`; started by the loop behind a sealed cycle (`agents/watcher_loop.py:2484-2485`).
- **When it can be met in a practice run:** the attribution, if the marker is damaged after Step 6 of the same cycle has read it. The live model's vote, if it is damaged after the recipe was taken (`retrain_check.py:603`, `:630`, through `retrain_swap.py:78`). The new model's vote, if it is damaged during the fit, up to about 70 minutes, because Step 5 asks at its start (`meta_prediction_optimizer_anti_overfit.py:5156`). The retrain could then go live; the next Step 6 stops. No program of TFM writes the marker during a run.
- **On which places they go on:** the rows' own; each is checked whole (SA:125-148) against split, session and the model's rule. The attribution's votes must also equal every sealed pool (`loop_attribution.py:76-80`). Rows without a place are refused there. No old counting by this way.

## B. The training target
- **Closed on 2026-12-27 by the last delta** (Beta 63): a row with a place gets its target only when all eight parts are there and finite; else Step 3 stops. What follows is the frozen state before it, unchanged.
- `holdout_quality.py`: a missing name counts 0.0 (`:93-97`); `max(0.0, min(1.0, x))` turns a NaN into 1.0 (`:125`).
- **An aligned row:** no holdout stops the worker (`full_scoring_worker.py:403-404`); its outputs are whole numbers 0 to 999, one for each target draw (SA:59-60, :75-83); an exception stops the worker (`:492-493`). At least one draw is compared, so match rate, both lanes and their mean are finite (`survivor_scorer.py:472`, `:513-516`); the three divergences are finite, because both shares are held above 1e-10 (`:474-481`). The dictionary is empty only without draws (`:440-441`).
- **One part can be missing:** `temporal_stability_mean` is made from 50 target draws on (`:491-496`, window 100). Below that its 20 percent count 0.0 for all survivors alike. `fewest_compared` (SA:37-42) guards the inputs, not the target. With 300 draws held back: 1,501 to 1,745 draws in the file. The package's tests use 10 target draws (`tests/test_sequence_alignment_s909a.py:108`).
- **Step 5 (B136)** refuses a target that is missing, null, no number, NaN or infinite (`meta_prediction_optimizer_anti_overfit.py:210-226`). It cannot see a NaN that has become 1.0, nor a 0.0 from a missing part.
- **Not excluded by reading:** a wrong number out of a graphics card.
- **Measured by the advisor** on the 22 saved survivor files of both practice runs: `rec/target_parts/`.
