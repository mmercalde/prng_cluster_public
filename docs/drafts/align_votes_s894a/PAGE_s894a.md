## Prior record

- **Searches** (`grep -rnE`, main `1238a39`): `combined.index`, `evening before midday`, `other session's draw`, `last_draw`, `time_order_key`, `l223a`, `e2e_grader`, `e2e_vote_harness` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (with `TB_RULING_REQUEST_*`), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`, `docs/drafts/`. Code: `git grep` for `combined_index`, `draws[-1]`, `[-n:]`, `len(history)`, `session` in all `*.py` outside tests.
- **ALREADY RECORDED:** the file stores evening before midday (`docs/DAILY3_CONSUMER_CONTRACT_v1.md` 4.1, 4.5); the retrain check's fault and correction, and that the walk-forward driver "has the same subject" (item 26 `READY_i26_land.md:44-50`; row B235; `SECOND_RUN_RECORD_20261225.md:33`); the Step 1 screen's block edge inside a date (`docs/drafts/item6_v1/CHECK_SCREEN_TRIAL_READINESS_20261204.md:131`, B-5); `last_draw` as last stored row (`X-ITEM6_R1_BETA_REVIEW.md:67`); evening grading on the real stream is not designed (row B131).
- **NEW:** the walk-forward fault shown by run; the same join in the Step 1 screen shown by run; run H's figures in `docs/LEADS.md` were made with this join.
- **CHANGES A RULING:** none found. One Beta review is touched (Part 3).
- **Not searched:** the host, SER8, the private repository, `logs/` (git-ignored), any real dataset, pointer or ledger. Input sums: OK. No test file was run.

# s894a: which draw does a vote count for?

**The mismatch is real.** On a file that stores the evening first, every vote of a two-session date is counted against the other session's draw. The harness names the wrong draw and the grader follows it.

## Table 1. Shown by run (made-up draws, main's own programs unchanged)

Each made-up draw is the first number of the pool Step 6 itself votes from exactly the draws before it. So the right join hits every time. This marks the join; it measures no hit rate.

| File | Draws in block | Counted against another draw | Hits reported: midday / evening / pooled | Hits joined by time |
|---|---|---|---|---|
| 1. Evening first | 80 | **80** | 0 of 40 / 0 of 40 / 0 of 80 | 80 |
| 2. Midday first | 80 | 0 | 40 of 40 / 40 of 40 / 80 of 80 | 80 |
| 3. Mixed by date | 80 | 40 | 20 of 40 / 20 of 40 / 40 of 80 | 80 |
| 4. Evening first, last date midday only | 81 | 80 | 1 of 41 / 0 of 40 / 1 of 81 | 81 |
| 5. Evening first, both block edges inside a date | 78 | 78 | 0 of 39 / 0 of 39 / 0 of 78 | 78 |

Example, case 1, vote 40: Step 6 votes for 01-21 **midday**; the harness names 01-21 **evening**; the grader counts it against 01-21 **evening**.

- **Reports by session:** the midday report holds midday draws against the evening's pools, the evening report the reverse. Pooled is the sum of both and cancels nothing.
- **Edge between two dates:** "seen" and "unseen" hold the same draws in time and in the file. Only the pairing is wrong.
- **Edge inside a date (case 5, seal 41):** the history holds 01-21 evening but not 01-21 midday. The grader counts 01-21 midday, which lies **before** the seal in time. So yes, that can happen. Joining by time alone would then count 01-21 evening, which was already seen, so such an edge must be refused.
- **Who allows such an edge:** the gate refuses it (`agents/walk_forward_gate.py:1189`). The driver's default moves its start and its cuts to a new date, but not a `--range-end` given as a row number, nor `--block-cut index`. The harness and the grader check nothing.
- **The gate's slice A** has 5,026 rows on 2,513 dates, so two on each: all 5,026 would be exchanged. (From the gate's settings and contract 4.1; no draw file was read.)

## Table 2. Every place that joins by row or by length

"By run" = shown by my script. Everything else is by reading.

| Place | What it joins | By | Right, evening first? | Used today? | What depends on it |
|---|---|---|---|---|---|
| `e2e_vote_harness.py:796` | vote t to a name | row | **No** (by run) | Yes | driver, gate, retrain check, console import |
| `e2e_grader.py:526`, `:1223` | pool t to the drawn number | row | **No** (by run) | Yes | driver, gate, `compare_settings.py` |
| `e2e_grader.py:813` | draws before the block, for the frequency control | row | Yes, if the edge is between dates | Yes | that control |
| `e2e_walk_forward.py:2869` | pool t to the grader's drawn number (rank) | grader's number | Inherits the fault | Yes, by hand and by the gate | model choice `prev_block_*` |
| `agents/walk_forward_gate.py:1851` | the two arms' hits, draw by draw | grader's number | Inherits the fault | Apply is off; first real test not run | row B203, item 29 |
| `wf_arm_pools.py:219` | a block's first pool | lowest number | Yes; no draw is joined | By hand | calibration pools |
| `compare_settings.py:319`, `e2e_miss_report.py:580`, `e2e_vote_npz.py`, `attribution_cycle.py:541`, `why_report_runner.py` | votes to grader rows | grader's number | Inherit the fault from walk-forward files | By hand | their reports |
| `e2e_build_run_copy.py:525` | names for a list of grade draws | row | Names match their rows | Nothing found that reads it | none |
| `agents/retrain_check.py:554-565` | vote t to the draw at place t in time | time | **Yes** (item 26) | Off; on in practice runs | the retrain decision |
| `utils/step1_screen.py:344`, `:246` | vote t to row t; block edge | row | **No** (by run: 0, 80 and 40 of 80) | **No:** needs `--step1-objective screen_*`; default is the survivor count | window choice, if switched on |
| `prediction_generator.py:2186` | the sealed pool's target | date and session | Yes | Yes | the live loop |
| **Live loop's own grading:** `pool_contract.py:1001`, `:1765`; `chapter_13_diagnostics.py:317` | sealed pool to draw | date and session | **Yes** | Yes | counted grades, miss streak |
| **The 300-draw run's 300 live grades** | the same code | date and session | **Yes** | finished | its record |
| **The 300-draw run's five retrain decisions** | vote t to row t | row | **No** (recorded) | finished, corrected since | its record |
| `loop_attribution.py:56` | grade t to row t, then compares the names | row, checked | Stops with an error; never counts wrongly | Practice only; there played draws are added in time order, so right | attribution report |
| `import_practice.py:674` | rebuilt vote to sealed pool, compares the names | row, checked | Says "not recorded"; right in practice files | Yes | the console's rankings |
| `stage_release.py:1133` with `agents/watcher_loop.py:2113` | the real stream's last draw | last row, then time | See note | No: no `configs/real_stream.json` | row B131 |
| `chapter_13_diagnostics.py:242` (legacy) | pool to the last row | row | No | No: the loop uses `sealed` | none |
| `backtest_pools.py:210`, `evaluate_pools.py:23` | pool to draw | date and session | Yes | No | none |
| `global_state_tracker.py:267`; `chapter_13_orchestrator.py`; `scripts/practice/` | no vote joined to a draw (the first reads windows of last rows) | n/a | n/a | Yes | features; none; none |

**Note, real stream (by reading only):** a real version adds whole dates, so its latest draw in time is always an evening, while the pool was sealed for the midday. `watcher_loop.py:2113` then refuses (`EXPECTED_SEAL_TARGET`). It would stop, not grade wrongly. It belongs to row B131.

**Left to s893a:** Step 3's holdout position, the train and label split, the target and the sieve window all number draws by file row.

## Part 3. The correction, in words (untested)

**Root cause:** number t means "t draws came before" in Step 6 and in the live grader, but "row t of the file" in harness and grader. The two differ on every date stored evening first.

**Chosen way: number the draws by time in both programs.** The function exists: `pool_contract.time_order_key`. The stored file and the vote itself do not change; only the list of names held in memory is sorted.

| File | Change | Lines |
|---|---|---|
| `e2e_vote_harness.py`, `main` | sort the names (`identity`) by time after loading; refuse a seal or block edge at which the rows before it are not the earliest draws | about 7 |
| `e2e_grader.py`, `load_dataset`, `run` | sort the loaded rows by time after the sum check; the same refusal for block and control edges | about 9 |
| `agents/retrain_check.py`, `_orderings` | expect the harness's name to be the draw at place t in time, no longer row t | about 2 |

- **Together or not:** these three must land in one commit. With the harness alone, the grader refuses its files as "stale target" and the retrain check refuses each renamed vote. The driver needs no change.
- **Pinned sums:** the driver is given both sums at start, so a run's command needs the new ones. The grader's sum also stands in `tests/test_e2e_vote_ordering.py:53` and `tests/test_step1_screen.py:56`.
- **The other way:** change only the grader, so that it looks up place t itself (one file, about 9 lines). I advise against it: the pool files would keep naming the wrong draw, and the console import and per-session counts read that name.
- **Finished records** stay as they are. The corrected grader refuses an old evening-first pool file by name, so old and new cannot mix unnoticed.
- **The gate's first real test (B203, item 29)** should wait for this. Both arms are exchanged alike, so a setting that really helps would tend to look like chance, and a test on slice A would spend one of its tries on that.
- **The one check:** `align_check.py` on the corrected tree. Cases 1 to 4 must give 0 draws counted wrongly and every hit; case 5 must be refused.
- **Step 1 screen:** same root cause, not used, so not part of this. Correct it before it is switched on.
- **Order of work:** land after s893a is read. If Step 6's own numbering changes, the harness follows, since it calls Step 6; the names must still be those of Step 6.

**Rulings and reviews touched**

- Beta `X-E2E-GRADE_R1:65` asks for the "original zero-based combined record index". The vote keeps its number; the draw it is counted for changes.
- WP-3 and `CLAUDE.md`, "Beta reviews": a review before commit, because the grader serves runs that count.
- R26 (one draw, one row; owner, 2026-11-24, 18:57): unchanged.
- Owner, 2026-12-26: no reordering of the stored history. Kept.

**What the finished walk-forward figures mean:** run H's grades, among them the counted 22 hits of 904 midday draws (`docs/LEADS.md`), came from this harness and grader design on the evening-first file. By reading, they compare almost every pool with the other session's draw. They therefore say little about Step 6's own forecasts, in either direction. Which numbering its survivors were found under is s893a's subject.

## Question for the owner

1. After the correction, should run H's kept pool files be counted once more against the right draws, as a new descriptive record beside the old one? It needs no training and no vote. Those draws have been looked at before, so it could not be a counted test.

ALIGNMENT 4: mismatch shown yes, 80 of 80 draws in a block; other places wrong and used: 0; correction 3 files, about 18 lines; questions for the owner 1
