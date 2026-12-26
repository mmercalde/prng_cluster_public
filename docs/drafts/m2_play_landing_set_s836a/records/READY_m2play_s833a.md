# READY: M2, one play by itself, the last small pass (s833a)

Base: e08f9ba644 (`git rev-parse --short=7 HEAD` printed `e08f9ba`; full sha: e08f9ba644ac26539ce91c08cf7dad38e92a5394)
Proof and scratch folders: `/tmp/s833a_VsMm`, on this machine; removed at the end of this job.
Input check: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s833a_inputs`: exit 0.

## Prior record

Searches run in this worktree:
- `grep -rniE "play_once|step1-search-open|HORIZON_UNKNOWN|_kill_trees"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (with the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: one line, row B117 (`docs/TODO_CONSOLIDATED.md:450`), a test row on hash fields that does not decide anything here.
- `grep -nE "\bB(40|41|234)\b" docs/TODO_CONSOLIDATED.md` for the rows of this subject.
- Read: `m2/POINTS.md` whole, `m2/READY_lw41.md` whole, Gemini's review at Q1, Q3 and Q4, and the code lines named below.

| Item | Label |
|---|---|
| Selfplay runs by itself when TFM is idle | ALREADY RECORDED: row B41; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` |
| The four defects | ALREADY RECORDED: `m2/POINTS.md`, points 1 to 4 |
| Their fixes and four tests | NEW |
| Anything that changes a ruling | none |

Not searched: the host, SER8 archives, the private repository, the owner's ruling files under `logs/`, and project files outside the repository.

## The four points: all closed

Lines are in `scripts/practice/play_once.py`; tests are in `tests/test_play_once.py`. Each test fails on the package as given (`red_before_pass.log`) and passes now (`green_whole.log`).

| Point | What changed | Its test |
|---|---|---|
| 1. The search is opened before Step 1 | `:51` and `:357`. After the draws are made, main's `cmd_publish`, which item 54's set-up also uses, gives them a version, a pointer and a lineage. Main's `open_search` then records the search in the play's own `prng_analysis.db`. Step 1 gets the id (`:366`), and Step 1 and the episode read the published version of the draws. The refusal `HORIZON_UNKNOWN` is unchanged. | `:543`. Uses main's generator, publisher, opener, Step 1's own check of the search and the real `utils/search_horizon.py`. Before: `HORIZON_UNKNOWN: ... no search record and no search bounds given`. |
| 2. A stop ends the whole family | `:142`, called at `:242`, `:305` and `:309`. In the shape of `_kill_trees`: `/proc`, by process id and start time. It holds each process first, so none can start another unseen, then ends them all and waits up to 10 seconds. It starts only from a process that the play itself started. | `:570`. The stand-in for Step 2 starts a child in its own session. Before: the child survived the stop. |
| 3. Programs that hold the card or the RAM disk | `:39`, `:45` and `:109`: the names in the point, and `bash -l FILE`. The PWC pair is `persistent_worker_coordinator` and `pwc_worker_service`. The text of a `bash -c` is still not read. | `:576`. Before: all 12 names, `clear_ramdisk.sh` and `bash -l` were missed. |
| 4. Too few survivors | `:371` to `:375`. After Step 1: "Step 1 kept 2 survivors, the episode needs at least 3." and exit code 1. The 3 is `k_folds`, read from the play's `configs/selfplay_config.json`. | `:590`. Before: the play went on. |

Item 54 is on main, so its test and the RAM-disk test now use main's own files, without a skip or a stand-in (`:537`).

## Tests

`tests/test_play_once.py` whole: 59 passed, none skipped, 31 seconds, largest process 171 MB. The four new tests on the earlier text: 4 failed. Both ran with the `env -u ...` line of the brief and `CUDA_VISIBLE_DEVICES=`, one test process at a time, in `git archive HEAD` trees. Before the runs, a search of the file for real paths found only names inside made-up folders. The preload ran only with its base moved.

`package_m2play_s833a.diff` applies to an empty tree, and `delta_s833a.diff` to the package as given; both give the same two files, byte for byte.

## The owner's five lines

1. After landing, from the VM101 checkout: `nohup /home/michael/venvs/torch/bin/python scripts/practice/play_once.py /home/michael/m2_play_once_001 --commit HEAD </dev/null >/home/michael/m2_play_once_001.nohup.log 2>&1 &` (the command is unchanged).
2. It needs your yes for that run, an idle TFM, a free local card, a free port 5700 and a folder that does not exist yet. A waiting WATCHER counts as a running TFM.
3. Allow about 350 MB of disk plus the results (the earlier attack's estimate). The size of the results is not measured.
4. When you have kept what you need, remove the play folder and the log beside it. The next play replaces its RAM-disk copies.
5. Next piece of M2: WATCHER starts a play while TFM is idle and takes it back before the next draw.

## What TFM can do with it that it cannot do today

With one command, and once landed, TFM can make up its own draws and take one selfplay episode through Steps 1 to 3 and the episode, in a folder of its own. The episode can now tell how far the search read the draws, the known reason why the first play would have stopped at its last step. A stop also ends the learning on the card.

## Limits

- No real play has run. The steps are stand-ins in the tests, so running time, result size and the release of a real card are not measured.
- With 3 to about 24 survivors, Step 2 rejects every one of its trials: it wants at least 10 seeds and at most 40% of them (`scorer_trial_worker.py:393-394`, `:467-471`). By reading, Step 2 then still writes a config, so the play goes on with settings that nothing chose. The stop at 3 follows POINTS.md, which names the episode's need.
- A process whose parent had already ended before the stop, and which is in its own session, is not found.
- The publisher prints a warning in `draws.log` that the sealed grader cannot grade these draws. A play has no grading, so no outcome-known lines are written.
- `--commit` must name a commit that has item 54. The older sentence "item 54 must land first." stays for an earlier one.
- Row B40 records that a fresh checkout has no `schemas/field_mappings.json`. Whether a real play misses it is not checked.
- Gemini also named `ramdisk_preload.sh`, the ZMQ pair and other shell options. They are not in POINTS.md and were not added.

Nothing here measures hit rate.

Hand-landed paths: `scripts/practice/play_once.py`, `tests/test_play_once.py`. Nothing on main is changed.
