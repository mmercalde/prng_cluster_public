# READ: M2, one play by itself, one short read with three small points (s835a)

Base: e08f9ba644 (`git rev-parse --short=7 HEAD` printed `e08f9ba`).
Input check: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s835a_inputs`: exit 0.
Proof and scratch folders: temporary folders on the Kamrui, removed at the end of this job.

## Prior record

Searches run in this worktree:
- `grep -rnE "play_once|WINDOW 12|practice_first|M2.*selfplay|lr54_skip3"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (with the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: one line, in a U-34 review, on another subject.
- `grep -nE "\bB(40|41|234)\b" docs/TODO_CONSOLIDATED.md`: the rows of this subject.
- Read: the five files in `~/s835a_inputs/m2` (the package as applied) and the code lines named below.

| Item | Label |
|---|---|
| Selfplay runs by itself when TFM is idle | ALREADY RECORDED: row B41 (`docs/TODO_CONSOLIDATED.md:373`) |
| A fresh copy lacks `optuna_studies/` and `schemas/field_mappings.json` | ALREADY RECORDED: row B40 (`:372`) |
| The practice draws and window, 1,096 survivors | ALREADY RECORDED: `practice_first.sh` and the brief |
| Points A, B and C in the runner; the gap in part 1, question 2 | NEW |
| Anything that changes a ruling | none |

Not searched: the host, SER8 archives, the private repository, the owner's ruling files under `logs/`, and project files outside the repository.

## Part 1, the read: BREAK 0, GAP 1

Line numbers without a file name are in `scripts/practice/play_once.py` as delivered here.

**1. The search record.** Yes, the opener and Step 1 agree, before and after the change. Step 1 checks the generator, the modes, the draws, the seeds and the number of trials (`window_optimizer_integration_final.py:2115-2142`). It does **not** compare the window. A record with another window would pass, and the episode would then read the wrong horizon from it (`utils/search_horizon.py`, `_space_span`). So the record and the command now take the window from one place, `WINDOW` (`:51`), and a test compares them.
Nothing was found that touches a database, pointer or ledger outside the play's folder. The opener uses `learn/prng_analysis.db`; Step 1 uses the same name from its own folder, `learn`; the pointer lies in `learn/data/practice/play_once/`. This was read, not traced.

**2. `kill_family`** (`:150`).
- *A process the play did not start:* only in theory. It follows parent numbers from a process the play started. In two places that process may already have ended and been collected: `:313`, and a signal just after `:303`. Its number would have to be reused within that moment, out of 4,194,304 numbers. The probe ran it on an ended leader and it did nothing.
- *A parent that has ended:* a child in its own session is then not found. s833a already states this limit.
- *Hanging, or stopped and alive:* three probes with about 140 processes in many sessions, all still starting new ones: none left after 0.09 s, and an unrelated process stayed alive. If the runner itself is killed with SIGKILL in that short moment, stopped processes can stay.
- **GAP (not changed):** a process stuck inside the kernel, for example in the card's driver, cannot be ended. `kill_family` gives up after 10 seconds, but the `wait()` after it (`:303`, `:314`, `:318`) has no limit, so the runner would wait with it.

**3. The look for another run.** Ordinary commands still pass: 16 were tried (vim, nano, less, tail, pytest, py_compile, pylint, git, `bash -c`, `bash -n` and others) and none was refused. The look goes by file name only, so another project's `python3 coordinator.py` would also stop a play; the message names it.

## Part 2: A, B and C closed

**A. What a fresh copy lacks, and the clean tree.** `optuna_studies/` is made at `:374`. `st1` and `spool` lie in the play folder, outside the checkout (`:229-231`). `schemas/field_mappings.json` is now copied when the source has it (`:356-359`), and its hash is in Step 1's record.

| File in the checkout | `git check-ignore -v` |
|---|---|
| `prng_analysis.db` | ignored, `.gitignore:156` |
| `prng_analysis.db-wal`, `-shm` | **not ignored** |
| published versions, pointer, draws, truth files, `field_mappings.json`, `dataset_provenance/*.json`, `train_history.json`, `holdout_history.json` | ignored, `.gitignore:41` |
| `optimal_window_config.json`, `optuna_studies/` | ignored, `:158`, `:157` |
| `.s172_accumulator/`, `.s172_checkpoint/`, the two survivor files | ignored, `:83`, `:61`, `:84-85` |

`search.json` lies outside the checkout. The `-wal` and `-shm` files exist only while a program has the database open. In the made-up play, with the real opener and Step 1's real check, only `prng_analysis.db` was there after the chunk was opened, before publication. No change was made for them. If someone opens that database with another program during Step 1, the finalizer can refuse.

**B. The dates.** The spec, the 800 draws and the holdout of 14 are now those of `practice_first.sh`: 786 published draws, 2021-06-01 to 2022-06-28. The name does not change the draws: the rows are the same under both names. The old start date gave the same draw values too; only the dates differ. The gate's own date check accepts them (`test_dates`).

**C. The window.** Step 1 gets `--test-both-modes` and the seven `--warm-start-*` values of `practice_first.sh`, and the search record holds the same. After Step 1 the stop now reads "Step 1 kept 449 survivors, Step 2 needs 450." The 450 is one value, shared with the Step 2 command; the fold number 3 is gone.
**Survivors: 1,096 at 2^24 seeds**, the same number as the practice run. `count_survivors.c` follows the rule of the four kernels on the processor (14 seconds, 4 threads). All 1,096 come from the variable-skip mode and none from the constant mode.

## Tests

`tests/test_play_once.py` whole: 59 passed before, 59 passed after (29 seconds, largest process 172 MB). No test was added; four were extended, one of them with two cases. On s833a's runner those five cases fail, each on its own point (`red_on_s833a.log`; for that run only, the fixture got back the config file that runner reads). Before the runs, a search of the file for real paths found only names inside made-up folders. One test process ran at a time.

`package_m2play_s835a.diff` on an empty tree and `delta_s835a.diff` on s833a's files give the same two files, byte for byte.

## Limits

- No real play has run. Steps 1 to 3 and the episode are stand-ins in the tests.
- With fewer seeds than the default (`--max-seeds`), fewer survivors are kept, and the play can stop after Step 1.
- Nothing here measures hit rate.

Hand-landed paths: `scripts/practice/play_once.py`, `tests/test_play_once.py`. Nothing on main is changed.
