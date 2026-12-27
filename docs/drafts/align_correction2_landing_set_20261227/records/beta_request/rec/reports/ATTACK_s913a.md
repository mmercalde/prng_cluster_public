# s913a: attack on correction 2 (package s909a), the half that was not tried

## Prior record
- **Searched** at `1354f9e` with `grep -rnE` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/`. The ten patterns and their first hits are in `logs/prior_record.log`: the setting's name, "correction 2", the four task numbers, the extra log line, log formats, damaged markers, the console's `LeftOut`, `Step1Screen`, "not lost", the fallback to one by one.
- **Found:** one mention of correction 2 (`X-ALIGN-WF_R1_ALPHA_REVIEW_REQUEST…:45`, "not built"). The rest I know from the inputs: `READY_s909a.md`, `ATTACK_s910a.md`, `READY_s911a.md`.
- **Labels:** GAP 1, 2, 3 and NIT 1 are NEW. The extra "Dispatch methods bound" line is ALREADY RECORDED (s910a NIT 2) and not counted. Nothing CHANGES A RULING.
- **Not searched:** git history, the hosts, SER8, the private repository, files outside the repository.

**Base:** `1354f9e`; trees are `git archive HEAD` + row 5, without and with the package + the console patch; all applied clean. The inputs' sum check (`sha256sum -c --quiet SHA256SUMS_lead`) printed nothing, exit 0. All data is made up. **Nothing here measures a hit rate.**

## Findings
**BREAK: none.**

**GAP 1. The package's tests notice 2 of 18 planted faults.** Table under point 7. The three that matter most:
- `survivor_scorer.py` can ignore the outputs it is handed, for the 19 inputs and for the target, and the chain test stays green: its `Spy` notes what is handed over, not what is used.
- The call that gives survivors their place can be removed from the Step 3 job maker, and nothing turns red.
- The screen's refusal is never tested. `test_other_vote_programs_refuse` looks for a class `Step1Screen` that does not exist and skips the check silently, so READY's "screen … run" (row 25) is not true.

The programs themselves are right on these lines. Proposal: `test_lines_s913a.py`, 17 tests, 6 seconds. All pass on the package, and each fails with its fault.

**GAP 2. A damaged marker is read as "setting off", without a word** (`logs/q1_damaged_marker.log`). In an aligned practice:

| Marker | Job maker | Step 5 |
|---|---|---|
| cut off | stops, but does not name the file | goes on, no rule in the record |
| cut off, seen from a retrain's clone | "off" | goes on, no rule |
| a list, in both places | "off" | goes on, no rule |

The loop's own reader refuses all of these by name, so this needs damage after the loop has read the marker, or a step started by hand. Beta's point on missing or damaged alignment information asks for a refusal. Proposal: `proposals_s913a.diff`, first two files; both programs then stop and name the marker. A marker that is whole but has lost its `practice` part still reads as off, also for the loop; the proposal does not change that.

**GAP 3. One damaged marker stops the console's whole practice import** (`logs/q8.log`). The package reads the marker outside every `try`. Two runs in one import, one with a cut-off marker: without the package both are shown; with it the import ends with an uncaught `LeftOut` and shows neither. Proposal: last file of the diff; both are shown again.

**NIT 1. Step 5's log lines change their format in every folder with a marker, real ones included.** The guard imports `agents.watcher_loop` before Step 5 sets up its log, so `2026-… - meta_prediction_optimizer_anti_overfit - INFO - X` becomes `2026-… [INFO] X`. The sentences are the same. I found no program that reads the old format. Proposal: third file of the diff.

## The eight points
**1. Real draws unchanged: done.** Eight kinds of folder, 74 files each, 592 compared (`logs/q1_*.log`): 199 byte for byte, 359 equal except clock, run ids and the sums of the changed programs, 34 different.
- **No marker:** 0 different.
- **Real-style marker, old practice marker, and the clones of an old practice, of a real-style folder and of a folder with an unreadable marker:** only 4 printed files each: `s3_jobs.stderr`, `s3_on_jobs.stderr` (the extra line) and `s5_off.stderr`, `s5_on.stderr` (that line and the log format).
- **List marker:** only the two Step 5 files.
- **Unreadable marker:** 12. The job maker now stops with exit 1 (`Failed to generate jobs: Expecting value…`), so its jobs, chunks and that worker run are missing. Before, it went on. The other two are Step 5's log.
- **Equal in value everywhere else:** Step 3 jobs, chunks and rows (batch and one by one, with and without holdout, `--step2-apply on`); Step 5's matrix and record; Step 6's prediction and seal, `--record-training-input` on and off; the wrong-target refusal; harness pools; attribution matrix; next draw; recipe contents.
- **Limits:** Step 5's fit was a stand-in. Its record held no recipe in either tree (no Step 2 pin for the made-up files), so recipes were compared through `recipe_of`.

**2. The safeguard, run: done, 3 of 3** (`logs/q2_safeguard.log`). A live model made before the package, aligned live against unaligned retrain, and the reverse are all refused. Each ends "Nothing was trained; the live model stays", with every live file (37, 37, 38) byte for byte the same. A control of the same kind is compared and goes live.

**3. No real mode: done, none** (`logs/q3_no_real_mode.log`). Policies equal; `loop_real_mode`, `retrain_histories` and `loop_regime_search` off; retrain approval "person"; no `real_stream.json`; no added line names a switch.

**4. Protected and not lost: done** (`logs/q4_*.log`). Five cycles, split 71, 74, 77, 80, 84, one draw changed at a time. No step saw a draw too early, and every held-back draw was used later. Both planted faults were seen. My first "lost" check was blind, because the 14 inputs made from the whole history react to any draw; it now counts only a survivor's own inputs. The blind log is kept.

**5. Rows 5, 20, 25: done, 3 of 3** (`logs/q5.log`).
- Row 5: a failing batch with placed rows ends with exit 1 and no result file.
- Row 20: the recorded skips equal the gaps; 0 of 50 pool numbers differ from the plain rule; `per_skip` is refused.
- Row 25: the miss report (exit 2) and the ranker (exit 1) refuse and leave no output.

**6. Size: done** (`logs/q6_*.log`). 100,000 survivors: 1.9 s constant, 15.5 s variable, peak 272 MB, all placed. 20,000 against 20,001: 0 places differ. Step 6's vote with 20,000 rows: 8.7 s, 0 of 200 differ from the plain rule, peak 494 MB.

**7. One fault in each of 18 program files: done, 2 noticed** (`faults.py`, `results/q7.txt`). Own test first (12 cases). Its other 16 were left out because they cannot notice these faults: the planted ones only ask that *something* is wrong, and the walk cases do not reach the changed lines. Then the other files named here. The smallest line for each is `test_<name>` in `test_lines_s913a.py`.

| Fault in | What it does | Other files run | Noticed |
|---|---|---|---|
| `pool_contract` | wrong next draw, evening-only stream | none needed | **own test** |
| `loop_attribution` | pool looked for by the old skip | none needed | **own test** |
| `survivor_scorer` (inputs; target) | own outputs ignored | history guard (2 cases), step1 screen | no |
| `full_scoring_worker` | failed batch falls back to the old counting | history guard (2 cases), play once | no |
| `generate_step3_scoring_jobs` | no survivor gets its place | history guard (2 cases), retrain swap | no |
| `meta_prediction_optimizer…` | record does not name the rule | r16, b196 | no |
| `prediction_generator` | two-session history is sealed | item50a, vote ordering | no |
| `retrain_check` | refusal no longer names the setting (still refuses) | retrain histories | no |
| `retrain_swap` | recipe does not name the setting | retrain swap, retrain histories | no |
| `watcher_loop` | setting counts outside a practice stream | loop real mode, practice streams | no |
| `e2e_vote_harness` | records the old skips | vote ordering | no |
| `e2e_miss_report` | counts placed rows from the first row | its own, console attribution | no |
| `e2e_step5_ranker` | the same | none: only a forbidden file names it | no |
| `play_once` | aligned first search gets no marker | play once, practice streams | no |
| `random_control` | pools for a draw that never comes | practice random control (34), console control, practice streams | no |
| `run_practice_loop` | unaligned first model joins an aligned practice | practice streams, play once, item54 (13 set-up cases of 74) | no |
| `sequence_alignment` | takes another stream's histories | none: no other file names it | no |
| `step1_screen` | counts placed rows from the first row | step1 screen, gate reservation | no |

Red before any fault: one `test_retrain_swap` case (no NVIDIA driver) and `test_loop_attribution` (the known miss-report sum). s911a's tests are a separate patch and were not in the tree. Its loop test may see some of these faults; I did not run it.

**8. The console: done** (`logs/q8.log`). The progress record says `practice` for the run with the setting, `off` without it, and nothing when there is no marker. The page's sentence was left, as told. See GAP 3.

## What went wrong on the way
- **Two test processes ran at once.** A call passed 120 s and the tool moved it to the background. The next calls then started beside it, and `timeout` twice left a pytest running after its wrapper had ended. These were clean baselines, with no fault planted. I stopped one leftover by its number, gave `run1.py` its own time limit, and checked by file times that the first fault runs after that did not overlap. Two earlier runs had also been moved to the background; I stopped and repeated them.
- **Cut off by my time limit, not counted:** `q7_base_test_step3_history_guard.log`, `q7_base_test_item4_step2_reach.log`, `q7_random_control_practice_control_1.log`. `…_control_c.log` was cut after 4 of 5 cases; the fifth is in `…_control_e.log`.
- **Three false alarms** in `test_practice_streams` came from my backup file inside the tree. They are marked VOID and were rerun.
- **Not run because of their paths:** `test_ll_feature_settings` (names a real dataset by default), `test_step3_stale_chunk_repro` as a test of its own (names the main folder; the history guard starts it as a helper on made-up files).
- Nothing was refused or blocked. No process passed 3 GB.

## Again on the fixed package
`T` is an empty folder whose path contains `s913a_tmp`; `OLD` and `NEW` are the trees without and with the package, inside `T`.
- Points 1 to 3: `q1.sh OLD NEW T none old_practice real unreadable`, then `q1.sh OLD NEW T list clone_old clone_real clone_unreadable`; `safeguard.sh OLD NEW`; `no_real_mode.py OLD NEW`.
- Points 4 to 6: `five_cycles.py NEW none|leak|lost`; `other_roads.py NEW T/run`; `sizes.py NEW attach N 1|piece|vote`.
- Points 7 and 8: copy `test_lines_s913a.py` into `NEW/tests`, then `pt.sh NEW LOG tests/test_lines_s913a.py` and `q7.sh NEW TAG NAME… -- tests/test_lines_s913a.py`; `console.py NEW`; `damaged_marker.py NEW T/dm`. The set-up line needs `gitenv.sh`.
- `faults.py` stops with an error if a fix has changed a line that it plants in.
- With my proposals: the package's 12 cases and 16 of my 17 lines pass; the set-up line was not rerun there. In the real-style folder the same 4 printed files differ, now by the extra line alone. `compare.py` still words that as "another log format".

ATTACK CORRECTION 2, SECOND HALF: real draws unchanged: Step 3 yes (except a folder with an unreadable marker, where the job maker now stops), Step 5 yes (log format changes), Step 6 yes, files compared 592, different 34 (s3_jobs.stderr, s3_on_jobs.stderr, s5_off.stderr, s5_on.stderr in folders with a marker; with an unreadable marker also exits.txt, res_on.json, s3_jobs.stdout, s3_on_jobs.stdout, s3_on_worker.stderr, s3_on_worker.stdout, chunk_0000.json, chunk_0001.json, scoring_jobs.json, scoring_jobs_on.json); safeguard 3 of 3; no real mode yes; five cycles protected yes, not lost yes, planted faults seen 2 of 2; rows 5, 20, 25 run 3 of 3; sizes yes; planted faults in program files noticed 2 of 18; BREAK 0; GAP 3; NIT 1; not done: none
