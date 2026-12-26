# READ l202a: every finished practice cycle explains its own model

**Verdict: BREAK 0, GAP 1, NIT 3. It can land, together with `b140_one_line.diff`.** The report only watches. It cannot start on a real loop. The records I recomputed are true. The gap is in the test, not in the program.

Base: `53f2404`, then `package_i26_land`, `package_join_land`, `package_i27_land`, `package_l200a`, `b140_one_line`. All five applied cleanly. `SHA256SUMS_lead`: all files match.

## Prior record

**Searches** (this worktree, `grep -rlE 'LL-8|attribution_cycle|loop_attribution'`, files hit): `docs/PROJECT_FILE_CATALOG.md` 0, `docs/TB_RULING_*` (requests included) 0, `docs/PROPOSAL_*` 0, `docs/CHAPTER_*` 0, `docs/*_AUDIT.md` 0, `docs/BACKLOG.md` 0, `docs/TODO_CONSOLIDATED.md` 1, `docs/LEADS.md` 1, `docs/exchange/` 26, `docs/drafts/` 130. I read matching lines in the to-do list and in LEADS, and lines of the item 16 review request. The other hits were only counted.

| Item | Label | Where |
|---|---|---|
| LL-7 and LL-8 are on main and only watch | ALREADY RECORDED | `docs/TODO_CONSOLIDATED.md:230` |
| b140 needs one more line | ALREADY RECORDED | READY_l200a, top |
| A cut report is not made later; a STOP can wait up to 120 s | ALREADY RECORDED | READY_l200a, Limits |
| 180 lines against 85 | ALREADY RECORDED | READY_l200a, Limits |
| GAP-1, NIT-1, NIT-2, NIT-3 below | NEW for this package | this page |
| Changes a ruling | none | |

**Not searched:** the hosts, SER8, the private repository, the owner's ruling files (`logs/`), item 16's code (not among my inputs).

## What TFM can do now that it could not do before

| What | Where | Shown by |
|---|---|---|
| Each finished practice cycle writes each survivor's seed, rank and signed feature shares, and the model's checkpoint sum, in its own folder | `agents/watcher_loop.py:2015`, `:2018`; `scripts/diagnostics/loop_attribution.py` | `tests/test_loop_attribution.py`, `probe_truth.py` |
| A failed or slow report is one line and the loop goes on | `agents/watcher_loop.py:2034` | the same test, runs "fails" and "too slow" |

## Findings

**GAP-1. The test does not look at the settings file.** `tests/test_loop_attribution.py` leaves `watcher_policies.json` out of the comparison altogether. I planted a report that sets the retrain pause to 1 in that file, and the test stayed green (`probe_faults.out`, fault 3).
- How likely: not today. The program writes only to `data/attribution_work` and the cycle's own folder. A later change could slip through.
- Smallest correction: compare the file too, without its `loop_attribution` section.

**NIT-1. Changing `mode` closes a retrain request that is waiting.** WATCHER's approver binds a decision to the checksum of the whole settings file (`agents/watcher_trigger_approval.py:856`, `:896`, `:1134`). Any edit while a request is kept gives `POLICY_CHANGED`. This rule is older than the package and holds for every setting. By reading, not run.
- How likely: only when someone edits the file while a request waits. The landing changes main's file; practice workspaces that already exist keep their own copy.
- Smallest correction: say in the landing note to change `mode` only when no request waits.

**NIT-2. A report started late stops with a raw error.** Once the next draw is graded, `loop_attribution.py:63` looks up a row that this cycle's dataset does not have: `IndexError` (`probe_kill_first_late_grades.out`). There is no record, and nothing else is touched.
- How likely: only when someone starts the program by hand for an older cycle.
- Smallest correction: skip grades at or beyond the end of the cycle's own dataset.

**NIT-3. All reports of a workspace share one work folder** (`loop_attribution.py:25`). If a report outlives its killed loop and the next cycle's report starts meanwhile, one of them can lose its record. In five staggered starts, two lost the later record. No record was mixed or false (`probe_kill.out`).
- How likely: rare. An orphaned report ended in about 2 seconds here.
- Smallest correction: none needed; or put the cycle's name in the folder name.

## The five points

**1. It only watches: yes.**
- **Late pool:** no. The report starts after the pool is sealed and `cycle.json` is written. In practice the next draw is staged only after the learner has returned, so it waits too. The cost is up to 120 s per cycle.
- **Item 16's real loop:** the report returns at its first line there, without waiting. That is by reading this base and item 16's review request. Its package also changes `_complete`, so the two must be merged by hand.
- **Loop killed during the report:** the report lived on for 2.3 s and left no record, because its output pipe was gone. It held no lock: the workspace claim was free at once, and the cut cycle read as finished. 33 runs of the runner's tree check during that time all passed.
- **Report killed by its limit:** its work folder stays until the next report. The runner's checks accept it.
- **Stop file:** seen after the report, up to 120 s later.
- **Restart:** a finished cycle is not explained twice; a second start is refused.
- **Disk:** see point 5.

**2. Real draws: it cannot start.** `_explain` returns when there is no practice request, before it reads the setting (`agents/watcher_loop.py:2021`). `--loop` never sets one. The approve and reject commands set one only for a workspace with the practice marker (`:3199`). `start()` refuses a practice request without that marker (`:1603`), and with it demands a practice lineage and pointer.
**Item 26:** neither the settings file nor the new program is in the recipe (`agents/retrain_swap.py:41-48`, `:51`), so the landing does not make a retrain be refused through the recipe. For a waiting request see NIT-1.

**3. The record is true.** On a made-up neural net with 320 survivors, in three cycles:

| Check | Result |
|---|---|
| Five signed shares per cycle, recomputed with LL-7 | largest difference 0.000000003 |
| Seeds, and the first 20 ranks against the sealed pool | equal |
| All 320 ranks against the model's scores (one cycle) | equal |
| Checkpoint sum against the model file and the sealed record | equal |
| Model changed before cycle 2 | cycle 1 names the old model, cycles 2 and 3 the new one |

The change of model was a stand-in, not a real retrain. For a refused retrain I only read the code: the loop's checkpoint file changes only when a new model has gone live (`_adopt_live_model`), so the record names the old one.

**4. 23 lines can go without losing any of the four things ordered.** All in `loop_attribution.py`:

| Lines | What goes | What is lost |
|---|---|---|
| 57, 59-66, 69-71, 73, 75-79 (18) | the graded draws, the rebuilt votes and their check against the sealed pools; LL-8 then gets an empty list of draws, as it already does in the first cycle | LL-8's hits against misses, and one safety check |
| the two time and memory fields, their two imports, `started` (5) | the report's own cost | nothing that was ordered |

I would keep the 18: they are what lets LL-8 compare hits with misses. Even without all 23 the package stays well above 85.

**5. Size.** The builder measured 0.79 MB per cycle at 1,096 survivors. That gives about 240 MB for 300 draws and about 580 MB for 730 cycles (a year at two draws a day). Each cycle adds 10 files. The practice runner's tree check reads the names of all of them: 0.25 s more at 300 cycles, 0.59 s at 730, a few times per draw. The walk-forward gate looks in each cycle folder for one named file only. Retrain clones are git clones and do not copy `loop_runs/`. I found nothing that fails by it.

## Planted faults: 3 of 4 caught

| Fault | Caught |
|---|---|
| 1. A slow report raises an error into the loop | yes |
| 2. The report writes its outcome into the finished `cycle.json` | yes |
| 3. The report changes a retrain limit in `watcher_policies.json` | **no** (GAP-1) |
| 4. The question "is this practice?" is gone | yes |

To save time, each fault ran against two of the test's four runs: "off", and the one where the fault acts. Fault 3 was not run against "fails" and "too slow"; those leave the same file out.

## What I ran

One test process at a time, two threads. Peaks were measured for the first two files only.

| Test | Result |
|---|---|
| `tests/test_loop_attribution.py` | 1 passed, 42 s, 634 MB |
| `tests/test_b140_loop_staged_name.py` with the one line | 38 passed, 2 s, 98 MB |
| `tests/test_retrain_swap.py -k recipe` | 4 passed, 1 s |
| `probe_truth.py`, `probe_faults.py`, `probe_kill.py` | as above |

The first start of the attribution test failed while loading, because `tests/` was not on the Python path. With the path set it passed.

**Fixed paths:** a search for `/home/michael` finds nothing in the attribution and retrain-swap tests. b140 names `daily3` pointers only under its own temporary folder (`tests/test_b140_loop_staged_name.py:69`). The workspaces of the attribution test and of my probes were under `/tmp/l202a_tmp`.

## What I did not run

- `tests/test_practice_loop_item54.py` and `tests/test_watcher_loop_lane_a.py` as files. The builder reports both green.
- b140 without the one line: the builder reports it red.
- Any training, tree model, graphics card, real Step 6, or a cycle that abstained.
- A full disk.

## Limits

The numbers come from small made-up data. Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

Scratch: `/tmp/l202a_tmp` and `/tmp/l202a_env.sh`, removed. The applied patches were taken out of this worktree again. Nothing was staged or committed.
