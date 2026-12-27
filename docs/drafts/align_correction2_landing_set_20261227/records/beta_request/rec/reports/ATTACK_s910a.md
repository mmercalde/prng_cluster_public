# s910a: attack on correction 2 (package s909a), by somebody who wrote none of it

Base: c46c784 (`git rev-parse --short=7 HEAD` = `c46c784`). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0. Trees: `git archive HEAD`, then rows 2, 3, 5, then the package, then `console_limitation.diff`. All applied clean, in `/home/michael/s910a_tmp.xWIh/{old,new}`, which was removed at the end. No process was killed for memory. The highest peak was 0.52 GB (`chain_worlds.py`). Nothing was refused or blocked except one removal command (`rm -rf cl_new/*` with a relative path), which the safety check stopped. I did not retry it; I wrote to fresh subfolders instead. **One slip:** the first clone probe tried to open `/home/michael/distributed_prng_analysis/scoring_chunks/chunk_0000.json`, the remote base path written into the job file. The file does not exist, so nothing was read. The probe now passes `--remote-base-path <clone>`. No test file was run with pytest; every run is one of my plain scripts. Nothing here measures hit rate.

## Prior record
- Searches: `grep -rlE "sequence_alignment|[Cc]orrection 2"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` at c46c784. One hit: `docs/exchange/to_beta/X-ALIGN-WF_R1_ALPHA_REVIEW_REQUEST_walk_forward_vote_own_draw.md:45` ("correction 2, not built"). The code was searched by behaviour: every caller of `_generate_sequence(`, `extract_ml_features(`, `extract_ml_features_batch(`, `compute_holdout_hits`, `compute_holdout_quality(`, `get_survivor_skip(`, `next_draw_key(`, `get_cpu_reference(`, `get_pytorch_gpu_reference(`, every reader of `holdout_features`, `pool_skips` and `loop_workspace.json`, over the whole package tree. Old copies (`backups/`, `apply_*`, `fix_*`, `patch_*`, `test_*`, `step6_restoration/*_PATCH.py`) were skipped.
- Labels. The 29 roads, the rule and the refusals: **ALREADY RECORDED** (`READY_s909a.md`, `PATH_TABLE_lead.md`). BREAK 1, BREAK 2, GAP 1 to 3 and NIT 1 to 3: **NEW**. No item **CHANGES A RULING**.
- Not searched: git history, the hosts, ser8, the private repository, project files outside the repository.

## First question: which consumer is missing from the table of 29?
**None missing as a program.** Every hit of the behaviour search falls in a row:
- 3, 4, 5: worker and scorer.
- 10 to 15: Step 6.
- 19, 21, 25: harness, screen, miss report and ranker.
- 23: attribution, through `pool_skips`.
- 26: `e2e_step3_harness`, `e2e_step5_shim`, `e2e_walk_forward(_selftest)`.
- 27 and 28: old trainers and `reinforcement_engine`/`generate_ml_jobs`.
- 29: Chapter 13, `per_survivor_attribution`.
- `holdout_quality.py` makes the target from the features it is handed.
- `practice_streams.py` and `synthetic_draw_injector.py` make draws, not survivor outputs.

**But rows 3, 6 and 7 miss one state: a folder that is not aligned.** The job maker passes every key of a JSON survivor file through (`generate_step3_scoring_jobs.py:82-130`). The worker uses a place whenever a row carries one (`full_scoring_worker.py:398-405`), and it never asks whether the folder is aligned. That is BREAK 2.

## BREAK
1. **An empty or null place on every row: Step 6, the retrain's check (`full_vote_matrix`) and the attribution vote the old way, without a word.** Cause: `utils/sequence_alignment.py records_of` tests the place's truth (`any(found)`), not the key, so `{}` or `null` everywhere comes back as "off". Shown in `readback_probe.log`: the Step 6 vote and the check are right by the rule for 0 of 4 survivors, with no message. The worker does stop, but with a bare `TypeError`. The trigger is a damaged scored file. With `--record-training-input on`, Step 6's sha256 binding to the training input would refuse an edited file. With it off, nothing does. Fix: P1, two lines.
2. **Placed rows in a folder that is not aligned: the worker lays them by the places, on that folder's draws, without a word.** Shown in `readback_probe.log`: "off folder: job maker's rows keep the place: True", and the worker scores "without a word" on another stream's draws. Step 5's guard runs only in an aligned folder, so a model is made and its record does not name the rule. Step 6 then votes by the places. The road: an aligned practice's scored or survivor JSON handed to `--survivors` in any other folder, a real one included. The normal real input is the Step 1 NPZ, which cannot carry the record, so this needs a wrong file handed in. Fix: P2, three lines in the job maker. Step 6 has no such check either; that is GAP 3.

## GAP
1. **A place of another window, or a negative gap: Step 6 and the check vote wrong without a word.** Shown with `window_first_row` + 3 and with gap −1: right for 0 of 4 at both. The worker refuses the first ("row 78 is not behind the last hit") and scores the second silently. Nothing after Step 3 checks a place against the walk, the window or the history. This is the same class as an edited `skip` on main.
2. **The aligned target falls to 0.0 on an exception, with one warning line.** Neither the aligned label path (`full_scoring_worker.py:475-490`) nor the old one stops: an error in `extract_ml_features(own_outputs=…)` becomes `holdout_quality = 0.0`. I did not find a natural trigger.
3. **Step 6 never asks whether its folder is aligned.** Placed rows vote by the places anywhere, and unplaced rows vote the old way in an aligned folder: no message either way. Only the sha256 binding (when on) and Step 5's guard (aligned folders only) stand in the way.

## NIT
1. **Reverse count with a reverse threshold of 0.** A strategy that ends with 0 matches is overwritten by a later one (`_variable`, `back == 0`), so attach refuses a correct survivor ("the sieve counted [1, 0] … has [1, 1]"). This was 2 of 159 worlds, both with threshold 0.0 (`rev_zero.log`). Real thresholds are above 0, and it is a refusal, not a silent fault. Fix: P3, two lines.
2. **Question 3.** In a retrain clone with the setting off (a real-style marker, and an old practice marker), the job maker's exit code, stdout, `scoring_jobs.json` and chunk are equal byte for byte in both trees. Only stderr has one more line: `[INFO] Dispatch methods bound to WatcherAgent: …`, from importing `agents.watcher_loop`. It goes to the Step 3 log only (`run_step3_full_scoring.sh:453`, `eval`); nothing parses it. P4 avoids the import in three lines.
3. **`walk.session` is never compared with the history's session after Step 3.** A row marked "evening" votes on a midday history (shown, 4 of 4 "right" by row number). Text numbers such as `"123"` are accepted silently, with the right value.

## What held, with numbers
- **The chain on 159 worlds** (`chain_worlds.py`, `chain_worlds.log`). My own oracle is a plain loop over the generator, written from the rule and from the kernel source. It does not use `utils/sequence_alignment.py` or the builder's REF.
  - Worlds: windows of 8 to 50 draws; constant (gap 0, 16 or random) and variable survivors; 0 to size−1 trailing misses; trials sharing one window and overlapping windows; survivors shuffled in the file; 0 to 2 bare entries at random places in Step 6's input; the split moved by 1 or 30; midday-only and evening-only worlds.
  - Stations: walk; Step 3's input rows and outputs; target; `holdout_hits`; Step 6 vote; seal skip; the check's matrix; attribution through the real `loop_attribution.explain` up to LL-8 (I used the builder's driver function, not its REF); then the retrain (new attach, inputs, target, check, next vote); and a vote 2,000 draws behind the window in 15 % of worlds.
  - **113,242 comparisons, 0 different.** 2 worlds were refused (NIT 1).
- **Real clone: yes.** The real `_make_clone` and the real `make_loop_workspace.py create` were used, with the git clone replaced by a copy of the tree's programs (the `copy_test_programs` method) and the offline check by a pass. The clone's marker names its source. The real job maker in the clone attached all 7 rows with the retrain's split (`draws_compared` right, 7 of 7). The real worker CLI then scored 7 rows, and `holdout_hits` equals the oracle for 7 of 7 (`clone_probe_aligned.log`).
- **Protected and not lost** (two cycles per world, not five). In every world and both cycles, Step 3's input rows were exactly `[window end, split)`, never a draw at or after the split, and the target was exactly `[split, split + 10)`. After the move, the inputs included every draw revealed since. A planted fault for each half was not repeated; the builder's are in its test.
- **`_jump`:** 54 comparisons with a plain loop, steps up to 300,000, seeds including 2^48−1 and 2^63+5: 0 different. The "overflow encountered" warning comes from numpy scalar multiplication and is harmless: wrap-around modulo 2^64 keeps modulo 2^48 exact. No program sets `np.seterr` or turns warnings into errors (searched).

## Not tried
- Question 6 in full: only the job maker's files were compared, in clones with no setting, an old practice marker and a real-style marker. Not compared: a `--record-training-input off` run, both sessions, an unreadable marker, or Step 5 and Step 6 outputs.
- Question 5: Step 3 one by one, the harness's skip record, and `e2e_miss_report`/`e2e_step5_ranker` were not run.
- Question 7: five cycles in a row, and planted faults.
- Question 8: 100,000 survivors, and 20,000 against 20,001 (the piece size).
- Question 9: setting back one line per program file.
- The console JS.

ATTACK CORRECTION 2: missing consumers 0 (one uncovered state of rows 3/6/7: placed rows in a folder that is not aligned); BREAK 2; GAP 3; NIT 3; chain on 159 worlds, comparisons 113242, different 0; real clone keeps the setting yes; real draws unchanged yes for the job maker's files in clones with the setting off (stderr one extra INFO line), not shown for the rest; protected yes; not lost yes (two cycles, not five); program files whose fault no test notices not tried; not tried: q5 runs, q6 beyond the job maker, q7 five cycles and planted faults, q8 100k and 20,000/20,001, q9 mutations, console JS
