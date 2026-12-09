# Observation Console — Phase O1 build report (task s139a, row B110)

Worktree clone of `6b7f2c3`. Nothing committed, pushed or launched. No GPU, rig or network use.

## Prior record

**Searches run** (from the repo root; `/bin/grep` because the shell `grep` skips `*.json`):
- `/bin/grep -rln -i 'observation.console\|observation_console' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/console_v1 docs/research/console`
- `/bin/grep -n 'CD-21' docs/TODO_CONSOLIDATED.md`; `ls observation_console` (absent before this task).
- Recorder format: `scripts/rig_gpu_recorder.py:122-161` (fields `host`, `seq`, `host_ts`, `cards[]`, `sample_s`).

**Documents that decide, authorise or record the subject:**
- Proposal §4 (quadrants), §5 (strip, events), §13 "Phase O1": `docs/research/console/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md:243-353, 675-688`.
- O0 report §7, smallest O1 scope: `docs/drafts/console_v1/O0_RECONCILIATION_20261130.md:353-389`.
- `docs/TODO_CONSOLIDATED.md:140` (separate track, must not delay the build order), row B110 (`:290`), row B115 (`:295`, owner answers 2026-12-07 20:34, `OWNER_RULING_lead_recommends_20261207.txt`).
- `docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md:26` (Console has its own track; status only).

**Labels:**
| Item | Label |
|---|---|
| O1 offline prototype, four quadrants + strip + timeline, synthetic fixtures | ALREADY RECORDED (B110; proposal §13; O0 §7) — this task builds it |
| Panel provenance (source, sha256, copy time, mtime) and word states | ALREADY RECORDED (O0 §7) |
| Fleet strip from recorder files only; `/training` placeholder; Q1 aggregate only | ALREADY RECORDED (B115 Q1, Q2, Q4, owner 2026-12-07) |
| `sha256_at_copy` in a copy manifest, state "changed since copy" | NEW (follows CLAUDE.md rule 9; no ruling changed) |
| State "not labelled SYNTHETIC - refused" for an unlabelled fixture | NEW |
| `observation_console/fixtures/.gitignore` with `!*.json` | NEW (root `.gitignore:41` ignores `*.json`; root file not touched) |

**Not searched:** the host, ser8 (nothing on SER8 checked; O0 §8 items stay UNVERIFIED), ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` ruling files (cited from the to-do only).

## What was built

`observation_console/` — Python standard library only; static HTML/JS/CSS; no CDN, no external fetch.
- `serve.py` — `ThreadingHTTPServer` bound to `127.0.0.1` (hard-coded, no host option). Routes: `/`,
  `/static/{app.js,style.css}`, `/api/panels`, `/api/panel/<id>`, `/training` (CD-21 placeholder, B115 Q2).
  Panel ids come from a fixed registry; files are opened only by registry name inside `fixtures/` or
  `static/` (realpath containment check). Each panel envelope carries `synthetic_label`, `source_file`,
  `sha256` (of the bytes actually parsed), `sha256_at_copy`, `copy_time`, `file_mtime`, `states` (words).
- `make_fixtures.py` — seeded (`random.Random(139)`) generator; rebuilds every fixture byte for byte
  (checked: two runs, identical sha256) and writes `SYNTHETIC_copy_manifest.json`.
- `static/` — page with Q1–Q4, infrastructure strip, event timeline; inline SVG charts; text via `textContent`.

Panels and the state each one demonstrates:
| Panel | Fixture | State shown |
|---|---|---|
| Q1 candidate landscape | `SYNTHETIC_q1_pool_aggregates.json` | ok — pools: id, arm, size k, identity, outcome state only; plus a 1,000-cell synthetic practice landscape labelled "normalized support, NOT a probability" (O0 §7 allows the landscape on synthetic fixtures) |
| Q2 model diagnostics | `SYNTHETIC_q2_model_diagnostics.json` | ok — NN curves; LightGBM shows "not provided by this model family" for gradients/LR/dead neurons |
| Q3 selfplay activity | `SYNTHETIC_q3_selfplay_episodes.json` | ok — historical replay vs synthetic practice, failure reason |
| Q4 learning curves | `SYNTHETIC_q4_walkforward.json` | DEVELOPMENT — incumbent/challenger vs `k/1000`, n, Wilson 95% |
| Q4 sealed pool grades | `SYNTHETIC_pool_grades.jsonl` (deliberately absent) | not available |
| Infrastructure strip | `SYNTHETIC_rig_gpu_recorder.jsonl` (recorder format) | stale (1 of 3 hosts) — rrig6600c last sample 2 h before copy |
| Event timeline | `SYNTHETIC_event_timeline.jsonl` | ok — labelled "observations, not instructions" |
| Chapter 13 cycle history | `SYNTHETIC_chapter13_cycle_history.jsonl` (truncated on purpose) | unreadable |

## Files added (sha256)

```
08808b4f7c19ab06a6cabe04efd26d6c3c1aeefcf8a2652f093ea7ade6ead60e  observation_console/make_fixtures.py
50243f2c681006af95e3fa143270ec35b90c49239068a624219171db6d58dd9a  observation_console/serve.py
f8c16ba0a4931e323fa7df762236f4534f1afed1332e4edbc622fbff4fc24717  observation_console/static/app.js
5580bd127b45970c47308ad115f4f45e54fc4ca9ee57639460ca420f73d75dee  observation_console/static/index.html
f5ac38c0386c73be2b311a5b8a4d0e21802e9fb71a2db86a25bd2262ce198580  observation_console/static/style.css
17a1697386800c5bc7ffc584bdd4f060def2cd6ad4fce2cf422b5de6c67bb77b  observation_console/static/training.html
bbabc130593b2712304ba8b1705f457e91f4b8f091bebd52ad67a0297aeea71a  observation_console/fixtures/.gitignore
9d1f822bd9530fadab04023f5c085574dc47f0cae2b0da5a3984e37db0001067  observation_console/fixtures/SYNTHETIC_chapter13_cycle_history.jsonl
cdc33bc156847fa9ef32426ca7a491c8f8e29adfbc4d994e28c902cae77cbb2a  observation_console/fixtures/SYNTHETIC_copy_manifest.json
42224f2605ba1442a86f893a5c1da1e104192ef722323029ad927318e4e68b5e  observation_console/fixtures/SYNTHETIC_event_timeline.jsonl
c3d23a607dbcdb63b8010575403380c8465ffff825992aedab4ede545f1ef72c  observation_console/fixtures/SYNTHETIC_q1_pool_aggregates.json
326370fd059c995b3ab6829a1041f402ce0f0294aeacdb640d39d2caeaa0091f  observation_console/fixtures/SYNTHETIC_q2_model_diagnostics.json
ee4253fa5ce37e22fbf8f3740dfb8654b4baa00dced6f176b59d49f480d55001  observation_console/fixtures/SYNTHETIC_q3_selfplay_episodes.json
bb3708b3e195204c7dea6b5519b8a5d87b15bc075dff15c748bcdecfd4c462e4  observation_console/fixtures/SYNTHETIC_q4_walkforward.json
194b66ef8454db78af771ff2802a9f9c5b289ccff5a6d71641900b97ba2c873f  observation_console/fixtures/SYNTHETIC_rig_gpu_recorder.jsonl
3f2061ef448174013f502a94f084430d9782d6d0bed894aebe50f4a2aea351a1  tests/test_observation_console_o1.py
```
No existing file was changed. Untracked new `.py` files will redden the Phase-4 Gate 22 until landed.

## How to run on SER8

1. Copy the `observation_console/` folder (no other repo file is needed). Python ≥ 3.7 for the server; the test needs ≥ 3.10 (`sys.stdlib_module_names`).
2. `python3 observation_console/serve.py --port 7690`
3. Open `http://127.0.0.1:7690/` in a browser on SER8. Ctrl-C stops it. It reads nothing outside the folder and needs no network.
4. Optional rebuild of fixtures: `python3 observation_console/make_fixtures.py`.

## Test result

`python3 tests/test_observation_console_o1.py -v` → **Ran 12 tests, OK** (rc 0). Log: `logs/s139a_test_observation_console_o1.log`
(sha256 `01c9adbece514036724676b51e4e654483336e43a86ba856ac2232ffce8af462`). Also 12 passed under pytest (venv).
Tests: loopback bind (in-process and the one-command subprocess); every panel returns sha256 equal to the file's
and the SYNTHETIC label; missing file → `not available`; unreadable / DEVELOPMENT / stale in words; Q1 pool keys
are exactly the aggregate set; every fixture named and labelled SYNTHETIC; `/training` placeholder; path
traversal → 404; AST check: no forbidden import (`gpu_monitor`, `gpu_data_collector`, `system_monitor`,
`ProgressWriter`, `cluster_status`, `sqlite3`, `optuna`) and stdlib-only; static assets contain no external URL;
an audit hook (`sys.addaudithook`, `open` events) records every file opened while all routes are requested —
everything must lie in `fixtures/` or `static/`. The hook caught one real case during the build (a lazy
`_strptime` import from `/usr/lib/python3.10`); `serve.py` now uses `fromisoformat`, and the test is green
when run alone as well.

Caveat: the open-path test covers request handling; module import at start-up opens stdlib files, as any Python does.

## Open questions for the owner

1. Q1 includes a 1,000-cell synthetic practice landscape (O0 §7 allows it on synthetic fixtures) — keep it in O1, or aggregate only even in synthetic mode?
2. Copy-step contract: is a manifest with `copy_time` and `sha256_at_copy` per file the format O2/O3 should write?
3. Stale threshold for the fleet strip is 600 s between a host's last sample and the copy time — what value do you want?

## Fixes s141a

Fixes the **broken** findings F-3..F-9 and the F-12 design gap of attack s140a
(`O1_ATTACK_s140a_20261208.md`), plus test gaps F-14, F-15. Every feature is repaired, none removed. The source
files came from s139a. Line numbers are `observation_console/serve.py` (sha256 `f8942f4d…fe60`). Tests are in
`tests/test_observation_console_o1.py`, class `Fixes141a` (sha256 `256a1923…64b6`). Each test runs on a private
copy of `fixtures/`. The shipped fixtures are never touched.

| Finding | Fix (file:line) | Test | Red then green (fix removed → present) |
|---|---|---|---|
| F-3 unreadable fixture | `_read_bytes` OSError → `Unreadable` :109; panel word `unreadable` | `test_f3_unreadable_fixture` | RED FAILED → GREEN OK |
| F-4 unreadable manifest | `_manifest` raises `Unreadable`; per-panel `unreadable` :271 | `test_f4_unreadable_manifest` | RED FAILED → GREEN OK |
| F-5 missing key (Q4) | shape errors → `unreadable` + reason :319 | `test_f5_malformed_content_keyerror` | RED FAILED → GREEN OK |
| F-5 bad manifest date | `_parse_iso` → `Unreadable` with reason :123 | `test_f5_bad_manifest_date` | RED FAILED → GREEN OK |
| F-5 symlink escape | refused, `unreadable` "path escapes its folder" :101 | `test_f5_symlink_escape_refused` | RED FAILED → GREEN OK |
| F-6 no copy record | `not available: no copy record`, data withheld :272 | `test_f6_no_copy_record_not_ok` | RED FAILED → GREEN OK |
| F-8 copy vs clock | panel `stale (copy is N s old)` :301 | `test_f8_stale_copy_against_clock` | RED FAILED → GREEN OK |
| F-8 sample vs clock | host stale on age at copy **or** age now :174 | `test_f8_stale_sample_against_clock` | RED FAILED → GREEN OK |
| F-8 negative age | sample after copy → host `unreadable: …` :172 | `test_f8_sample_after_copy_unreadable` | RED FAILED → GREEN OK |
| F-9 SYNTHETIC check | exact field `label == "SYNTHETIC"` (every row for jsonl) :239 | `test_f9_label_exact_field` | RED FAILED → GREEN OK |
| F-12 Q1 leak | allow-list `_allow_q1` :214, applied :316 | `test_f12_q1_allow_list` | RED FAILED → GREEN OK |
| F-14 changed since copy | (feature held; test added) :286 | `test_f14_changed_since_copy` | RED FAILED → GREEN OK |
| F-15 SYNTHETIC refusal | (feature held; test added) :295 | `test_f15_unlabelled_refused` | RED FAILED → GREEN OK |

**Proof.** `docs/drafts/console_v1/s141a_red_green.py` takes a throwaway copy for each row. It removes that row's
fix from `serve.py` (one exact string that must match once), runs the row's test, then runs it again on the
unmodified copy. Log: `s141a_red_green.log` (sha256 `4fd24e29…0092`), ending `red-then-green: 13 of 13 proven`.
Full suite: `s141a_suite.log` (sha256 `4c09a55c…5054`), `Ran 25 tests … OK` (12 original + 13 new).

**Design notes**
- **Label format changed.** Every fixture and every jsonl row now carries `"label": "SYNTHETIC"`. The prose moved to
  `label_note` (`make_fixtures.py:19-21`; `app.js:73` shows both). The fixtures and the manifest were rebuilt, and a
  second build is byte-identical.
- **Clock.** `serve.CLOCK` (default `time.time`) can be pinned by a test. `COPY_STALE_AFTER_S = 86400` applies to
  every panel; the fleet strip uses 600 s for both its copy age and its sample age. A `copy_time` more than 300 s in
  the future is `unreadable`. **In a browser, the shipped fixtures now read `stale`**: their copy time is fixed at
  2026-12-08T08:00Z. That is correct behaviour.
- **No copy record withholds the data.** The panel still shows the file's sha256. A malformed manifest entry gives
  `unreadable` with the reason.
- **Last guard.** `do_GET` turns any other exception from a panel into `unreadable` with reason `internal error: …`,
  so a bad panel never drops the connection. Tests assert the specific reasons, so this guard cannot mask a removed fix.
- **Q1.** Kept: `pool_id`, `arm`, `pool_size_k`, `identity.{run_id, experiment}`, `outcome_state`. Everything else is
  dropped. The response lists only the dropped field *names*, in `withheld_fields`. The 1,000-cell landscape keeps
  `label/label_note/quantity/domain/values`, because O0 §7 allows it on synthetic data. It is served only from a file
  labelled `SYNTHETIC`. Open question 1 still stands.
- **Not addressed (out of scope for s141a):** F-16 (import/open test gap), F-17 (UI provenance and offline-JS test
  gap), F-19 (Host header).

## Changes s142a

Owner ask 2026-12-08 08:51 (row B110): light/dark setting, collapsible cards; plus the suite must run under `-m unittest`. serve.py is untouched.
- **Theme.** `observation_console/static/index.html:2` defaults to `data-theme="dark"`. Settings group at top right, `:14` (theme select) and `:18` (collapse all / expand all). `style.css:2` (dark) and `:11` (light) define the same variable set. Every other colour rule uses those variables. The banner (`:30`) and `.synthetic` stay yellow in both themes: yellow text on a dark ground in dark mode, dark text on a yellow ground in light mode. Charts get their colours from the CSS variables through CSSOM style (`app.js:43`, allowed by the existing CSP). Legends now name the colour in words (`app.js:6`, `:47`). `localStorage` is used only inside try/catch (`app.js:161-163`). No cookies and no server state. `training.html:14` loads app.js only to apply the theme.
- **Cards.** Each of q1-q4 (`index.html:26` ff.), the infrastructure strip (`:68`) and the timeline (`:78`) has a `.card-head` holding: a `<button class="card-toggle" aria-expanded aria-controls>` with the title, a `.card-state` and a `SYNTHETIC` label. The panels sit in `.card-body`. Collapsing sets `body.hidden` only (`app.js:180`), so the header stays visible. `load()` now returns each panel's state words (`app.js:140`). The header shows `ok` only when every panel is ok; otherwise it shows each distinct non-ok word (`app.js:196`). Before load, and when JS fails, it reads `not available`. Collapsed cards are remembered per browser (`app.js:209`). Collapse all / expand all is at `app.js:219`.
- **Import fix (outside the stated file fence, flagged for the owner).** The cause is the torch venv, not the test file: gruut-ipa installs a regular top-level `tests` package in site-packages. A regular package beats the repo's namespace `tests/`, so the module never loaded (`/usr/bin/python3` was already fine). The only in-tree fix is the new file `tests/__init__.py` (docstring only, 7 lines). I checked what it does to the other test files: `pytest --collect-only` on 7 files, including the 3 s172 tests that import `fixtures` and the e2e/ch14/step6 tests, gives the same 62 test IDs before and after. Run as scripts, the test files are unaffected. The full suite list was not run. Reverting the fix means deleting one file.
- **New tests** (`tests/test_observation_console_o1.py:406`, class `PageControlsS142a`, stdlib `html.parser` tree at `:362`/`:378`):
  - `test_s142a_theme_control_default_dark`
  - `test_s142a_both_theme_variables`
  - `test_s142a_collapse_button_per_card`
  - `test_s142a_collapsed_header_keeps_state_and_synthetic`

  Each was proven red by a page mutation (light default / span for button / header SYNTHETIC removed) and green on the real files. The module docstring lists both run commands.
- **Runs (from the worktree root, torch venv python3.10):**
  - `python3 tests/test_observation_console_o1.py -v` → `Ran 29 tests ... OK`, rc 0 (`s142a_suite_script.log`)
  - `python3 -m unittest tests.test_observation_console_o1 -v` → `Ran 29 tests ... OK`, rc 0 (`s142a_suite_module.log`; before the fix it was ImportError)
  - `python3 docs/drafts/console_v1/s141a_red_green.py` → `red-then-green: 13 of 13 proven` (`s142a_red_green_rerun.log`)
- **Visual check:** headless Chrome on 127.0.0.1, both themes, Q3 collapsed. Charts, heat map, banner and labels are readable in both. The card headers showed ok / `DEVELOPMENT; not available` / `stale (...)` / `unreadable`, which are the fixtures' designed states. The screenshots were not kept.
- **Landing list:** `observation_console/static/{index.html,style.css,app.js,training.html}`, `tests/test_observation_console_o1.py`, new `tests/__init__.py` (an untracked .py, Gate 22 note), this report. The 3 logs sit next to this report but are git-ignored (`*.log`), so a landing must force-add them or the record cites files nobody else can see.

## Changes s144a

Owner ask 2026-12-08 08:54 (row B110): show the pool-hit probability percentage in the prediction pool. Every figure is SYNTHETIC; no production path, GPU, rig or network was touched.
- **Served figures** (`serve.py:231-320`). For each pool, each step and each Q4 history entry the server adds `pool_hit_probability_pct`, `luck_probability`/`luck_pct` (k/1000: 20→2.0%, 50→5.0%, 100→10%, 300→30%), `difference_vs_luck` and `_text` (e.g. `+1.3 points`), and `calibration_label`. A missing, non-numeric, boolean, NaN or out-of-[0,1] estimate reads `not available`, never 0%. The label reads `calibrated on N graded draws` only when `calibration_state == "calibrated"` and N is a positive integer. Anything else reads `UNCALIBRATED estimate`.
- **Allow-list** (`serve.py:212-215`). `Q1_POOL` gains `created, pool_hit_probability, calibration_state, calibration_n`. `probability_steps[]` is kept only as `step, pool_hit_probability` (`Q1_STEP`). Pool contents and draw values are still dropped, and only their names are reported in `withheld_fields`.
- **Fixtures** (`make_fixtures.py:36`, `:185`). Pool sizes now cycle 20/50/100/300. The pending pools 003 and 008 have no estimate. Baseline-arm pools are marked calibrated with invented N; challenger pools are UNCALIBRATED. Each pool has the steps after sieve, after training and after vote. Q4 gains `probability_history`: a pool of 100 over 24 draws, with hits drawn at the luck rate, and the newest draw not graded. The new numbers come from a separate generator (`Random(144)`), so the Q2, Q3, fleet, event, ch13 and landscape fixtures and the Q4 origins are byte-identical to s142a (checked with `cmp`). The `pending` slot moved off the last pool so that the newest pool has a figure.
- **Page.** Q1 tiles (`app.js:84`): a large percentage with the luck figure and the difference beside it, and a one-line-per-step trail. Every percentage is drawn by `probFigure` (`app.js:76`), which puts the calibration label in the same element. The test asserts that the percentage field is used nowhere else. Q4 history chart (`app.js:116`): what the estimate said, a dashed luck line, a filled mark for a hit and an open mark for a miss. A draw without an estimate is left out of the line, not drawn at 0. Below the chart: graded/hits, the mean of what it said, and the luck figure. The collapsed Q1 header (`index.html:30`, `app.js:103`) shows the newest pool (latest `created`): `newest SYN-POOL-010: 7.6% UNCALIBRATED estimate (luck 5.0%, +2.6 points)`. Colours come only from theme variables (`style.css` tail).
- **New tests** (`tests/test_observation_console_o1.py:335`, class `ProbabilityS144a`, on a private fixture copy via the new base `_PrivateFixtures`; `Fixes141a` now inherits it unchanged):
  - `percentage_luck_difference_per_size`
  - `missing_estimate_not_available`
  - `calibration_label_always_present`
  - `allow_list_keeps_probability_drops_contents`
  - `step_trail`
  - `q4_history_line`
  - `collapsed_q1_header_shows_newest`

  `test_q1_aggregate_only` and `test_f12_q1_allow_list` were widened to the new allowed and derived fields.
- **Red-then-green:** `docs/drafts/console_v1/s144a_red_green.py` applies 13 mutations across `serve.py`, `app.js` and `index.html`, and every one of the 7 new tests is covered. Result: `13 of 13 proven` (`s144a_red_green.log`).
- **Runs** (torch venv, all four side by side):
  - script: `Ran 36 tests ... OK`, rc 0 (`s144a_suite_script.log`)
  - `-m unittest`: `Ran 36 tests ... OK`, rc 0 (`s144a_suite_module.log`)
  - `s141a_red_green.py`: `13 of 13 proven` (`s144a_s141a_red_green.log`)
- **Visual check:** headless Chrome on 127.0.0.1 in light (expanded) and dark (Q1 collapsed); both are readable. The screenshots were not kept.
- **Carried from s142a:** `tests/__init__.py` was copied in (without it `-m unittest` fails in the torch venv), along with the three s142a logs.
- **For the owner:** "calibrated" in the fixture is an invented state. No real calibration source exists yet; the real grader that feeds `calibration_n` is not built. The page will not show a number without its label.
- **Landing list:** `observation_console/` (`serve.py`, `make_fixtures.py`, `static/{app.js,style.css,index.html}`, fixtures `q1`/`q4`/`copy_manifest`), `tests/test_observation_console_o1.py`, `tests/__init__.py`, `s144a_red_green.py`, this report. The `*.log` files are git-ignored and need a force-add. sha256 values: serve.py `61f1a362…`, app.js `f8941859…`, test file `1cc544d9…`, red-green log `ef23b6c8…`.

## Changes s145a

Owner ask 2026-12-08 09:10 (row B110): a colour map for the Q1 heat map, and brighter colours. All data SYNTHETIC; no GPU, rig, network or production path touched.
- **Legend served** (`serve.py:298-345`, `_summarise_q1_landscape`). Ticks: 5 numbered values, lowest to highest of the file's own values (first = min, last = max). Unit: "normalized support (NOT a probability; calibration not established)". Cell sentence: "One cell is one number from 000 to 999. A brighter cell means more normalized support…". Layout: 50 per row, left to right then top to bottom. A landscape that is not a list of numbers (incl. booleans) is `unreadable`, never a made-up legend.
- **Colour follows rank.** The values are heavy-tailed; a straight min-max scale left nearly every cell dark. The page now colours by rank and the legend says so; the ticks are the values at lowest, 1/4, median, 3/4, highest. Flagged for the owner: if he prefers a linear value scale, it is a one-line change.
- **Palette** (`style.css` theme blocks, `--heat-0..9`): viridis stops, dark blue-purple to bright yellow, perceptually ordered and colour-blind-safe; luminance rises at every stop, contrast lowest-to-highest about 12:1. Kept in CSS variables, so the s142a "colours only through variables" rule still holds (it caught my first draft).
- **Page** (`app.js:204-280`): row labels 000…950, column labels +0…+40, hover or tap readout (number, value, unit, pool membership), colour bar with ticks beside the map, the explanation text under it.
- **Pool outline.** New fixture field `practice_pool_size_k: 20` (`make_fixtures.py:108`, allow-listed at `serve.py:218`); the server outlines the 20 highest-support numbers of the SYNTHETIC practice landscape (`practice_pool_members`), and the legend shows a sample outlined cell with its meaning. No production pool contents are served. Only the Q1 fixture and the manifest changed on regeneration (checked with `cmp`).
- **Outcome key** (`app.js:25`): hit / miss / sealed / pending each get an Okabe-Ito-derived colour per theme (`--outcome-*`), a dot and the state in words, in the pool table, on each tile, and in a key line above the table.
- **Tests** (`tests/test_observation_console_o1.py:507`, class `LegendS145a`, 5 tests): ticks match fixture min/max (and follow an edited fixture); unit, cell, layout and scale text plus row labels and readout; palette ordered/bright/contrasting in both themes; outline served, styled and explained; outcome key covers every served state in both themes.
- **Red-then-green:** `s145a_red_green.py`, 16 mutations across serve.py, app.js and style.css, `16 of 16 proven, covering 5 tests` (`s145a_red_green.log`).
- **Runs** (side by side): script `Ran 41 tests … OK`; `-m unittest` `Ran 41 tests … OK`; `s141a_red_green.py` `13 of 13 proven`; `s144a_red_green.py` `13 of 13 proven` (logs `s145a_suite_*.log`, `s145a_s141a_/s145a_s144a_red_green.log`).
- **Visual check:** headless Chrome, dark and light; screenshots kept: `s145a_q1_dark.png` (sha256 `a80b1eab…`), `s145a_q1_light.png` (`b75902c3…`).
- **Landing list:** as s144a plus `s145a_red_green.py`, the two PNGs, s145a logs (force-add). sha256: serve.py `c8c3e9ec…`, app.js `1f4dc3dc…`, style.css `004130bc…`, test file `b1155127…`.

## Fixes s150a

Attack s148x findings (row B110). SYNTHETIC fixtures only; no GPU, rig, network or production path. Proof lines are from `s150a_red_green.py` (fix removed -> RED, present -> GREEN; log `s150a_red_green.log`, **14 of 14 proven**).

| Finding | Fix (file:line) | Test | Red-then-green |
|---|---|---|---|
| A1 server | `serve.py:255` `_non_finite_to_none` runs on every parsed fixture (`:574`), names go in `not_available_fields`; `_json` strict, `allow_nan=False` (`:632`); landscape non-finite cell = that cell only (`:383`) | `Fixes150a.test_s150a_a1_non_finite_q1_is_figure_not_available` | RED failures=1 / GREEN |
| A1 browser | `app.js:412` parse failure = that panel `unreadable`; `part()` (`:55`) keeps one bad section local | `BrowserS150a.test_s150a_browser_parse_failure_is_panel_unreadable` | RED / GREEN |
| A3 | `serve.py:201` a null origin count = that origin's rate `not available` (a missing field is still F-5 unreadable) | `Fixes150a.test_s150a_a3_non_finite_q4_and_other_panels` | RED / GREEN |
| A6 | `serve.py:443` `said_valid`; `app.js:193` line draws only `said_valid === true`, the rest listed "not available (left out of the line)" | `test_s150a_a6_history_marks_valid_only`, `test_s150a_browser_bad_values_stay_local` | RED / GREEN (both) |
| A7 | `serve.py:291` `utc_epoch`, newest by parsed UTC (`:349`); unparseable/no zone/missing never newest; none -> header `not available` | `test_s150a_a7_newest_by_utc_time`; M02 equivalent on the new compare: `test_s144a_collapsed_q1_header_shows_newest` | RED / GREEN (both) |
| A4 | `serve.py:232` `FIELD_KIND`, `_picker` (`:456`): each field takes only its type, lists/objects/wrong scalars withheld and named | `test_s150a_a4_allow_list_checks_types` | RED / GREEN |
| A5 | `serve.py:466` `_allow_q4_history`: per draw `draw_id, time, said, hit`; top `pool_size_k` (luck derived), label, calibration state/n (needed for the calibration label - flagged for owner), entries | `test_s150a_a5_q4_history_allow_list` | RED errors=1 / GREEN |
| A13 | `app.js:261` one cell in tab order, arrows/Home/End move focus, readout follows (`aria-live`); `style.css:63` focus ring | `BrowserS150a.test_s150a_browser_heat_map_keyboard` (+ static) | RED / GREEN (tab stop and arrows) |
| ties | `serve.py:405` legend `ties` text "ties are ordered by number"; all-tied pool marker says "first k numbers in number order", never "highest"; `app.js:313` shown | `test_s150a_ties_ordered_by_number` | RED / GREEN (server and page) |
| A11 | `serve.py:287` always one decimal (`10.0%`, `30.0%`); s144a expectations updated to match | `test_s150a_a11_one_percentage_format` | RED / GREEN |
| M12/M15 | (no code change; test only) contrast from the CSS variables: banner, SYNTHETIC label, `state-ok`/`state-warn` on head, panel, page ground, both themes, >= 4.5:1 | `test_s150a_m12_m15_contrast_both_themes` | red under M12, M15 |

Browser checks run in local headless Chrome (`/usr/bin/google-chrome`, `--dump-dom`, loopback port 0 only) through a test-only handler (`_ProbeHandler`: probe script, localStorage seed page, one deliberately invalid panel reply). If Chrome is absent the `BrowserS150a` class skips and only the static checks run; on this box all 6 ran.

**Attack mutation rerun** (`s148x_mutations.py`, unchanged; `s150a_mutations_rerun.log`):

| Mutant | Now |
|---|---|
| M01, M03, M04, M10, M13, M14 | red (as before) |
| M05 missing estimate at 0% | red: browser_bad_values, browser_missing_said, a6 |
| M06 header never filled | red: browser_default_page, browser_bad_values |
| M07 stored theme ignored / M08 stored collapse ignored | red: browser_stored_theme_and_collapse |
| M09 card header always ok | red: browser_default_page, browser_parse_failure |
| M11 outcome colour never applied | red: browser_default_page |
| M12 / M15 light yellow on yellow | red: m12_m15_contrast |
| M02 | not applied: A7 removed the text compare it targets; the same mutation on the new compare (`>=` -> `<=`) is red (row "A7 = M02" in `s150a_red_green.log`) |

14 of 14 applicable mutants red, none green.

**Runs** (logs in this folder): script `Ran 57 tests ... OK` (`s150a_suite_script.log`); `-m unittest` `Ran 57 tests ... OK` (`s150a_suite_module.log`); `s141a_red_green.py` **13 of 13 proven**; `s145a_red_green.py` 16 of 16; `s144a_red_green.py` 12 of 13 - its "newest pool" mutation targets the text compare A7 replaced (same reason as M02).
**Not fixed here:** the pool outline (`--pool-mark` on `--heat-9`) is 1.26:1 in s148x_contrast; it is a non-text mark, outside this task's list (banner, label, state words).
**Landing list:** `observation_console/` (serve.py `114ef14d`, app.js `52ba1cce`, style.css `53ed2a33`), `tests/test_observation_console_o1.py` `d7abf8ba`, `tests/__init__.py`, `s150a_red_green.py` `525e36e2`, the copied s148x attack report and three scripts, s150a logs (force-add).
