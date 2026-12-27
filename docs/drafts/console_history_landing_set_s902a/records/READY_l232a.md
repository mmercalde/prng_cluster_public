# READY l232a: the console draws the full training history of a practice training (rows B128 (c), B111)

Base: 1238a39d5db6c6ab8c2480044326f48b0e9bce9f, with `package_control_console.diff` on it (it waits for Team Beta; not changed, not judged).
Proof and scratch folders: none left (everything was under `/tmp/l232a_base`, removed). Nothing staged, committed or pushed.

## Prior record

1. **Searches run:** `grep -rlis` for `training_history` and for `full training history|full recording|full training curves|full curves` over
   `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
   `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`, `docs/research/console/`; `grep -n` for the names of
   the page's functions over `observation_console/`, `tests/`, `docs/`.
2. **Found:** `docs/TODO_CONSOLIDATED.md:496` (B111: "the page does not draw them yet") and `:513` (B128 (c): "the page that draws the history" open);
   `docs/drafts/b128c_landing_set_s889a/READY_history_land.md:15`; `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md` (the block and its record);
   `docs/exchange/from_beta/X-B128C-CURVES_R1_BETA_REVIEW.md`; `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md`, "Practice records".
3. **Items:** the page draws the history: ALREADY RECORDED (B111, B128 (c)). The cache fills at about 111 full retrain records: ALREADY RECORDED (B111).
   The size and time of the one reply (question 1): NEW. Nothing here CHANGES A RULING.
4. **Not searched:** `logs/` (git-ignored, not in this worktree), the hosts, the SER8 archives, the private repository, project files outside the repository.

## What a person can see now

On `/training`, under "Practice runs", in "First training" or "Training of retrain n", in the fold of each family. Before, only the last ten rounds stood there.
All line numbers of functions are in `observation_console/static/app.js`; the tests are `FullHistory` in `tests/test_console_o2_practice.py`, unless another file is named.

| What | Function | Test |
|---|---|---|
| Training and validation error of every held round, all four families; for the neural net the learning rate too. A dashed line marks the step the model kept. The words say how many rounds ran, how many are held, and the step between them | `practiceHistory` :3868, `practiceHeld` :3797, `practiceKept` :3793, `practiceCurve` :3809 | :524 `test_every_held_round_is_a_point_in_all_four_families` |
| A step without a finite value is left open, named by its number, and never drawn as zero. Steps between thinned ones are not joined | `practiceSeries` :3803, `practiceCurve` :3809 | :542 `test_a_gap_breaks_the_line_and_is_named` |
| Left-out gradients, a refused (`invalid`) history and a figure that a layer does not have stand there with their reason. Faults of the recording are named | `practiceLayers` :3829, `practiceHistory` :3868, `practiceTraining` :3883 | :557 `test_what_was_left_out_and_an_invalid_history_are_named_with_their_reason` |
| Each layer: one choice out of all figures, one small chart for each layer; the exact name and definition under "technical details" | `practiceLayers` :3829, `PRACTICE_FIGURES` :3785 | :586 `test_each_layer_each_figure_and_each_epoch_can_be_chosen` |
| Weight histograms: a choice of step, 32 counts for each layer, weight and bias apart; the kept and the last step are named in the list | `practiceLayers`; drawn by the existing `o2WeightHistogramSvg` | the same test |
| A training without the history: today's ten rounds and one sentence, "This training ran without the full recording of every round." | `practiceTraining` :3883 | :575 `test_a_training_without_the_history_is_todays_page_and_one_sentence` |
| The part "Inside the neural net" no longer says "not recorded" where the training has the history; it names the place | `practiceNets` :4184 | :391 `test_the_net_does_not_deny_a_history_that_the_training_has` in `tests/test_console_map_practice.py` |

In the table of the four families, "steps kept" now names the neural net's step where the recording says it, so that the table and the chart agree.
The contract page and the runbook describe the view in a few lines each. The test page runner in `tests/test_console_o2_view.py` can now open a fold.

## Sizes and times

Made-up records: a first training and five retrains, neural net with 500 epochs and five layers, trees with 300 rounds.

- The reply: **6.6 MB**; the server makes it in 0.43 s. One neural net history is about 1.0 MB in it.
- Firefox without a screen, on this machine: the page stands **0.91 to 1.03 s** after the address is called (four loads). No chart of a history exists then.
- Opening a neural net's fold: 34 and 43 ms. Choosing another figure: 18 ms.
- Looked at 1210 pixels and in a window 500 pixels wide inside: readable; the charts do not run out of the window.

## Run

One file at a time, two threads each, at most 508 MB. No training, no graphics card. All paths of the tests are in temporary folders they make
(`tempfile.mkdtemp` in each `setUp`). `CommandLine` in `tests/test_observation_console_o1.py` starts the server with its default cache folder,
`~/tfm_observation_cache`, which does not exist on this machine.

| File | Passed | Skipped |
|---|---|---|
| `test_console_o2_practice.py` | 26 | 0 |
| `test_console_map_practice.py` | 14 | 0 |
| `test_console_attribution_view.py` | 17 | 0 |
| `test_console_random_control.py` | 6 | 0 |
| `test_console_o2_view.py` | 65 | 2 |
| `test_console_o2_serve.py` | 88 | 0 |
| `test_console_o2_trust.py` | 56 | 1 |
| `test_observation_console_o1.py` | 51 | 6 |
| `test_s263a_console_o2_attack.py` | 6 | 0 |
| `test_s271a_console_o2_attack.py` | 3 | 0 |

Planted faults, each put in once and taken out: **14 of 14** turned a test red (a: 3, b: 3, c: 2, d: 2, e: 4). The two packages apply in order on the
files of 1238a39 and give this tree, byte for byte.

Skipped: the checks that need a headless Chrome (none usable here; Firefox was looked at instead), and one that needs a real cache in
`TFM_O2_REAL_CACHE`, which this job may not read.

**Not run:** `tests/test_training_curves.py` and `tests/test_console_o2_ingest.py` (their programs are not changed; the first holds small trainings), the test
files of the package beneath that touch no file of this one, and anything of items 45 and 47.

## Questions

1. **The page loads every history of a run at once.** Six trainings are quick. The reply grows by about 1.1 MB with each training, so 100 trainings would be
   about 110 MB; that is reckoned, not measured. The smallest correction is in `serve.py`, which this job may not change: `practice_view` leaves
   `training_history` out of the one reply, and the existing route `/api/o2/practice/<kind>/<experiment>/<name>` gives it when a fold is opened.
   Shall that be built, and before which run?

## Limits

- "Ran without the full recording" is said when a training's record holds no history. The recorder also drops the history when the disk has no room for the
  report; the record does not tell the two apart.
- Where the recording stopped at its limit of 5,000 rounds, the kept step can lie beyond what is held. The page then says so and draws no line.
- The histogram's picture places the 32 counts between the recorded smallest and largest value, which are held with six digits.
- The browser times are from made-up records on this machine, not from SER8.
- Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## What forbids "on", and which run turns it on

There is no switch. It is on once both packages have landed and SER8 has the new page code. The package beneath must land first. It shows something with the
first practice training made with the recording, after its import and copy: a WATCHER retrain in a practice workspace made from 1238a39 or later has it by
itself; a first training is started by hand and needs `--enable-diagnostics --diagnostics-level full --training-curves`
(`docs/drafts/b128c_landing_set_s889a/READY_history_land.md:19`). The trainings of 2026-12-25 have no history.

Program lines: 135 added and 11 removed in `app.js`, 4 added in `style.css`.

## A look in a browser

Made-up records, not part of the package: the first training and retrain 1 have the history, retrain 2 has none. From the repository's folder:

```
python3 -B observation_console/serve.py --port 7699 --cache "$PWD/docs/drafts/console_history_l232a/look_cache"
```

Then open `http://127.0.0.1:7699/training#practice-root`. Ctrl-C ends it.
