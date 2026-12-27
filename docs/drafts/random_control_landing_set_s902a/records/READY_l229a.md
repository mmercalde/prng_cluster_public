# l229a: random control pools beside TFM's own, in practice runs. Built, ready for its read.

Base: 17eb8a5e315ecf2a327993545cd3955b715671df, with all 14 packages of `beneath/` applied in order (clean; `80747a8` is not in this base, so `01` was applied)
Proof and scratch folders: `~/l229a_base`, `~/l229a_scratch` (see "Clean-up" at the end)

**One thing went wrong in this job, first.** One of my test calls started pytest **without a file name**, which the order forbids.
`tests/test_watcher_loop_lane_a.py` holds no pytest tests, and my helper then passed an empty list. For 8 seconds pytest loaded old
scripts of the repository root. One of them, `test_100k_bidirectional_simple.py`, started `sieve_filter.py` on 100,000 seeds. It failed:
its dataset `daily3.json` does not exist in this worktree, so no draw was read, and it left no result. It ended by itself. It wrote 18
small job files (`test_*.json`, `forward_test_job.json`) and an empty folder `results` into my worktree, nothing found outside it. The
helper now refuses a call without a file. My removal of those files was refused by a safety check, so by the order's rule I
stopped there: they are still in the worktree, with a `watcher_decisions.jsonl` that a test left. None is in a diff.

## Prior record

Searches: `grep -rniE "random.?control|control pool|random pool"` in `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`,
`docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/TB_RULING*` (covers `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`; `B111|B112|B118` in `docs/TODO_CONSOLIDATED.md`; the page of l226a, read whole. The hits were read as search lines.

| Item | Label |
|---|---|
| Random pools sealed and graded beside TFM's in a practice run | ALREADY RECORDED as ordered and asked (`l226a/READY_l226a.md`; owner 12:16 AM, Beta 7:47 AM); NEW as a build |
| They cannot stand in TFM's own ledger (`seal_class` stops the loop) | ALREADY RECORDED: `READY_l226a.md`, "Why it stopped" |
| Uniform-random pools of the same k through the grader, as an offline check of the grader | ALREADY RECORDED: `X-E2E-GRADE_R1` line 34, `X-E2E-GRADER_R1` lines 73, 102-104 (`docs/exchange/to_beta/`) |
| The console's practice tables | ALREADY RECORDED: rows B111, B112, B118; extended here |

No item changes a ruling. Not searched: the host, ser8 archives, the private repository, project files outside the repository.

## What TFM can do now that it could not do before

A practice run seals really random pools beside TFM's for every draw before the draw is revealed, grades them with the same grader,
and the console shows TFM, the random control and mathematical chance side by side over the same draws.

| Point | Where | Its test |
|---|---|---|
| Place: `predictions/random_control/` in the practice stream's folder, own ledger, receipts, grades, master seed | `scripts/practice/random_control.py:119-128` | on and off, below |
| Master seed: made once from the operating system's randomness, under a lock, written whole; never again once a draw is sealed | `random_control.py:58-68` | `test_seal_and_grade_go_by_date_and_session`, `test_same_pools_after_a_retry_...` |
| Seed of a draw: from master seed, experiment, date, session; written in the record | `random_control.py:39-44` | `test_the_ordering_goes_by_seed_and_draw_alone` |
| Pools: one ordering of 000 to 999, cut at TFM's distinct counts from its sealed lines; 20 in 100 in 300 | `random_control.py:77-105` | `test_seal_and_grade_go_by_date_and_session` (18 cases) |
| Never after the reveal: refused if the draw is known, or if an intake was cut and may have read it | `random_control.py:83` | `test_same_pools_after_a_retry_...` |
| Not for real draws: the training history's own check, and only the practice runner calls it | `random_control.py:120-121`, `run_practice_loop.py:547` | `test_a_real_draw_cannot_get_it` |
| A fault or a hang is one line | `run_practice_loop.py:547-561` | `test_tfm_is_the_same_with_and_without_the_control` |
| Console: the three by name, the coverage by itself, joined by experiment, date and session | `import_practice.py:358-384`, `app.js:3865` | `tests/test_console_random_control.py` (5) |

**TFM's own bytes, on and off.** Whole practice loop, six draws, one retrain, played four times: off, off again, on, and with a control
that hangs or fails at every call. All files outside the control's folder, and every step's command and environment, are the same once
times, sums and process numbers are masked by the helper that was there. Three ids differ, between the two "off" runs as well:
1. `ch13_<32 hex>`, the name of a retrain request;
2. `learner_retrain_<32 hex>`, the name of a retrain's working copy;
3. `s5-<time>-<8 hex>`, the name of a Step 5 run.

TFM's sealed pools are compared without any mask. The switch itself in `watcher_policies.json` is the one setting that differs.

**Where the call stands.** In the practice runner, as the last thing before the draw is revealed (`run_practice_loop.py:638`), and not
inside `agents/watcher_loop.py`. It is behind Step 6 either way. Only there does a restart between TFM's seal and the reveal still
reach it. The grade follows the release (`:685`); the master seed and grades left open by a cut are made at the start (`:713`).

## How it is started

By itself. `watcher_policies.json:224` ships `random_control: practice`. A practice workspace set up after the landing has it; nothing else is typed.
- **Which run turns it on:** the next practice run that is set up after the landing.
- **What forbids "on":** its read, Beta's read and the owner's landing.
- The runs of 12-25 have their own copy of the settings without this section: the control stays off there, and the console reads "not
  recorded: this run sealed no random control pools".

A look in the browser, made-up numbers only, then open `http://127.0.0.1:7697/training#practice-root`:

    python3 -B observation_console/serve.py --port 7697 --cache "$PWD/docs/drafts/random_control_l229a/look_cache"

## Who reads the folder

Search: `random_control` in all `*.py`, `*.sh`, `*.json`, `*.js`, `*.html` outside `tests/` and `docs/`; and every `glob`, `rglob` and `walk` there
that could reach a ledger or grade file.

| Reader | What it does |
|---|---|
| `scripts/practice/random_control.py` | makes, seals and grades it (by `pool_contract.py`, unchanged) |
| `observation_console/ingest/import_practice.py:358` | reads it for the page; writes nothing there |
| `scripts/practice/run_practice_loop.py:61` | its check for links walks all of the workspace: file names and kinds, no content |

No program that trains, decides, triggers, approves or releases names it. `e2e_grader.py:767` has a function of a similar name; it is an
offline check and does not read this folder.

**Item 26's recipe** (`agents/retrain_swap.py:41-48`): no file of it is touched. `pool_contract.py`, Step 6 and `agents/watcher_loop.py` are not touched either.

## The three console points (`console_three_points.diff`)

- The sentence now reads "These figures describe this run so far."
- `/training#practice-root` opens at the practice part once both parts of the page are filled (`app.js:4156`).
- A hit is a tall bar, a miss a small grey dot below it (`app.js:199`). Seen with 300 draws in a headless Firefox. That picture shows the page
  from its top, so the opening at the practice part is shown by the test only.

## What was run

One test process at a time, in the foreground, two threads. Highest memory 0.63 GB. The tests need `PYTHONPATH=tests:.`

| File | Result |
|---|---|
| `test_practice_random_control.py` (new) | 22 passed |
| `test_console_random_control.py` (new) | 5 passed |
| `test_practice_loop_item54.py` | 74 passed, in four parts |
| `test_watcher_loop_lane_a.py` (script form) | 40 gates passed |
| `test_console_o2_practice.py` | 20 passed with the package alone, 21 with the three points |
| `test_console_map_practice.py`, `test_console_attribution_view.py` | 13, 17 passed |
| `test_u5_grading_output.py`, `test_first_seal_u8.py` | 42, 344 passed |
| `test_console_o2_serve.py`, `_view.py`, `_trust.py`, `test_observation_console_o1.py` | 88, 65, 56, 51 passed (9 skipped) |
| `test_loop_attribution.py`, `test_play_once.py`, `test_practice_streams.py` | 1, 59, 33 passed |
| `test_stage_release_k3.py`, `test_why_report_flags.py`, `test_loop_real_mode.py`, `test_loop_entry_real.py` | 15, 32, 83, 2 passed |
| `test_retrain_swap.py` | 63 passed, **1 failed: no NVIDIA driver here**; the same one fails on the base |
| `test_loop_entry_replay.py` | 1 passed, **11 failed: 10 because this machine is not `zeus-ubuntu-vm`, 1 waits for item 7**; the same 11 fail on the base |

Three existing test files changed. `test_practice_streams.py`: the new program is on its two lists, as `play_once.py` is.
`test_practice_loop_item54.py`: its file comparison leaves the control's folder out, as those numbers are random in each run.
`test_console_o2_practice.py`: the new sentence and one test (three points only).

**Planted faults: 12 of 12 caught.** Two got past the first form of my tests (seal by a line's place; a second start making a second
seed); I closed both gaps in the tests and planted them again.
(a) control in TFM's folder. (b) no seed; second seed at a second start; seed made after a seal; pool made after the reveal. (c) target by a
line's place; console join by a line's place. (d) cut at the asked count; not nested. Beside them: practice check removed; a hang
that is not caught; abstained draw dropped from the coverage. The three console points had no planted fault.

Fixed paths: in the named files `/home/michael` stands only in two comments (`test_watcher_loop_lane_a.py:1578`, `:1793`). Workspaces lie under
pytest's `tmp_path`, or under a folder of the test's own (`test_watcher_loop_lane_a.py:51`, `test_stage_release_k3.py:73`, `test_practice_streams.py:59`,
`loop_harness.py:34`).

**Not run:** `test_step1_random_screen.py` (it only shares the word) and the other test files that name `watcher_policies.json`, a settings file; no
training, no real Step 6, nothing of items 45 and 47.

Both diffs were applied in order on a fresh copy of the base and gave the same bytes as the tested files.

## Limits

- A hang costs a cycle up to 20 seconds at each call, two calls for each draw, before the line is written. It never stops the cycle.
- In normal use: about 0.7 seconds to start each call, and 0.6 seconds to grade draw 300 of 300 (measured with made-up draws).
- If one pool size abstains, only that size has no control for the draw.
- A control pool that is cut between its line and its receipt, and not repeated before the reveal, stays "not recorded".
- The console compares the sizes 20, 100 and 300 only.
- Steps 3, 5 and 6 were stand-ins. The first real practice run with it has not been played.
- One random control fluctuates by itself. Nothing here measures hit rate: TFM is judged only by whether its pools hit more often than
  k/1000 on draws the sieve never saw.

## Question

**Q1. Is a wait of at most 20 seconds for each call right?** The text says that a slow disk "delays no cycle". A control that must be sealed
before the reveal has to be waited for, or given up; 20 seconds is where it is given up (`watcher_policies.json:224`, `timeout_seconds`).

## Program lines

180 that are not blank (207 with blank ones): module 131 with its text, runner 20, console 51, settings 5. Tests and the three points are not counted.

## Clean-up

Removed, each by its full name: `/home/michael/l229a_base`, `/home/michael/l229a_scratch`, `/tmp/l229a_unused_check`. The test logs were in the
second one and are gone; the figures above are taken from them. **Still there:** the leftover files named at the top, in this worktree only.
Nothing is staged or committed.
