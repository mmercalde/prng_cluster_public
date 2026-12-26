BUILT: yes

Base: `e08f9ba` (the first command, `git rev-parse --short=7 HEAD`, printed `e08f9ba`; I did not print the full sha). Ships ON.
Proof and scratch folders: `/tmp/l168a_work` and a few `/tmp/l168a_*` files on this machine, removed at the end.
Input hashes: all match.

W is `agents/watcher_agent.py`, RB `tests/test_watcher_b109_round_b.py`, LB `tests/test_watcher_b109_loopback.py`, all with this package.

## Prior record

**My own document searches were not done.** The one command that held them was refused by the permission check, and I did not try it another way. The table rests on the searches in `READY_l161a.md` and `ATTACK_l165a.md`; the commands and scopes are there.

| Item | Label |
|---|---|
| A short start beside a WATCHER at work (BREAK 1) | ALREADY RECORDED: `ATTACK_l165a.md`, BREAK 1. The refusal itself is on main |
| GAP 1, 2, 3 and 5 | ALREADY RECORDED: `ATTACK_l165a.md`, GAP |
| A failed window in a short run is noted, and the next full start takes it up | NEW, follows from point 1 |
| A text when a used-up range ends a start | NEW, asked for by point 3 |
| The switch ships ON; a used-up range gets a next search | CHANGES A RULING, as `READY_l161a.md` says; asked for by the owner on 2026-12-24 |
| An ordinary stop in the middle of a window needs a person | ALREADY RECORDED: row B109, owner 2026-12-10. Kept |

Not searched by me: every document in `docs/`, VM101, SER8, the rigs, `logs/` with the owner's ruling files, the private repository.

## The points

| Point | Result |
|---|---|
| 1. BREAK 1 | **Fixed.** The rule now decides only that this run opens no next search (W:1277, W:5205, W:4961). The read's probe, widened to Steps 1 to 1, 2, 3 and 4, during each of Steps 1 to 5 of the first run: **20 of 20 second starts refused, and the first run finished and recorded its own window as passed**, the same as main with the switch on. Twelve tests in LB now run with the real rule. The test beside a live WATCHER now starts Steps 1 to 1, 2, 3, 4 and 5 |
| 2. GAP 1 | **Fixed by point 1.** A short run on a search older than the newest draw does Step 1 on the search's version and does not halt |
| 3. GAP 3 | **Fixed with a text** (W:4838). No next search is opened, so his limit of three stands. Every start that ends this way sends one text: why, and what to do. No halt |
| 4. GAP 5 | **Fixed.** Main's two guard lines stay; the package's own line comes after them. Both why-report suites are green |
| 5. GAP 2 | **Fixed with one line** (W:5536), at the end of the run, not at its start. The run's own newest version is put back |
| 6. Tests for faults | Table below |
| 7. The start after a used-up range | `python3 -m agents.watcher_agent --run-pipeline --start-step 1 --end-step 6`. An ordinary stop in the middle of a window still needs a person: his choice, kept |

**What follows from point 1**

- A window that fails in a short run is noted. The run goes on to its end, and the next start of Steps 1 to 5 or 6 opens the next search for it (W:4961).
- If a short run cannot count its own survivors, it goes on and that window is not judged (W:4987). Halting there turned one of the two safety suites red, so I did not keep that.

**Planted faults**

| Fault | Result |
|---|---|
| BREAK 1 put back | 29 tests red |
| D01, the test-mode mark stays on | red: `test_a_run_after_a_test_mode_request_may_loop` |
| D04, a window settled before Step 5 counts as passed | red: `test_a_used_up_range_without_a_pass_is_told` |
| D12, the pass of any search counts | red: the same test, another case |
| P05, the pin stays on after the run | red: `test_the_pin_and_the_older_version_end_with_their_run` |
| D11 exactly as the read planted it | **not red, and by reading it cannot be**: whenever another WATCHER is found, a window is found too, and that already blocks the step |
| D11 in substance: the look for a WATCHER at work taken out | 23 tests red, among them the one for a used-up range |
| Five more on my own new lines (no text; older version kept; a short run opens a search; a short run halts when it cannot count; a noted window judged again) | all red |

Without a fault all 38 of these tests are green.

**Two older tests changed on purpose**

- LB, `g_killed_before_the_halt_file` asked for a start with no text after the halt was cleared. That was GAP 3. It now asks for exactly one text, and still no second halt.
- RB, `test_a_single_run_opens_no_next_search` asked that a short run writes no notes. That was the cause of BREAK 1. It now asks for the note, and that the next full start opens the next searches.

`tests/test_watcher_b143_b144.py` is main's file again and no longer part of the package.

## Suites

Final code, in this git worktree, two threads, one test process at a time. Highest peak 0.56 GB; no memory kill.

| Suite | Result |
|---|---|
| round B | 193 passed (163 before) |
| loopback | 219 passed |
| round A | 139 passed |
| `test_b175_step1_child_manifest` | 88 passed |
| `test_watcher_b143_b144` | 61 passed |
| `test_attack_s467a_b143_b144` | 26 passed |
| `test_why_report_flags` | 32 passed |
| `test_why_report_auto` (script) | 24 of 24 gates, 21 of 21 mutants |
| `test_item54_inputs` | 67 passed |
| `test_practice_loop_item54` (`tests/` on the path) | 46 passed |
| `test_watcher_loop_lane_a` (script) | 30 passed, 0 failed |
| `test_watcher_safety_repairs`, `test_watcher_followup_repairs` (scripts) | both end with PASS, no FAIL |
| Also run: applied_record 45, trigger_approval 232, halt_persistence 59, b160 20, b140 35, b35_step2_pin 87 | all passed |

The suites that the read could not finish without git access are green here. `test_discovery_boundary` was not run, as ordered; `window_optimizer.py` is the same as in the package that was read.

**Fixed paths.** `/home/michael/distributed_prng_analysis` is in none of the files I ran. Dataset and pointer names sit in the tests' temporary folders, for example RB `release()`, `test_item54_inputs.py:469`, `test_practice_loop_item54.py:59` and `test_watcher_loop_lane_a.py:343`.

`test_why_report_auto` makes a scratch clone by itself (its line 996). I ran it because the brief names it; I ran no `git clone` myself.

## For the finisher

- Run `tests/test_discovery_boundary.py` on VM101; it needs more than 4 GB.
- **Run the two safety suites in a clone, not in the live tree.** With the switch on they open `prng_analysis.db` in the folder they run in, and create it if it is missing. On main they do not.
- `test_why_report_auto.py` needs `--out` with a new folder under `data/` of the tree.

## Limits of the whole package

These replace the limits in the older READY.

- **An ordinary stop or kill in the middle of a window needs a person** at the next start from Step 1. This now holds for short runs too.
- A used-up range gets its next search only at a start of Steps 1 to 5 or 6 that somebody makes, and only if its last window passed at Step 5 or failed with tries left. Otherwise he gets a text and opens the next search by hand.
- That text comes at every such start, not only once.
- A failed window noted by a short run stays noted, even if a later short run does better. The next full start then opens the next search.
- Survivors that a short run could not count are only in the log. Nobody gets a text.
- After an ended search, "loop-back 0 of 3" is correct but odd to read, and the same start logs an ERROR line about an unfinished loop-back.
- A text can come more than once if WATCHER is killed right after sending it. Late texts arrive newest first.
- After a busy database a direct run is not tried again by itself. A request that already did work is filed as failed, with the reason.
- If the newest version cannot be read while Step 1 starts on an older search, Step 1 runs with a warning and the next step refuses, as on main. No test covers this.
- With an older search, Steps 2 to 5 learn from the draws that search saw, and Step 6 predicts from the newest ones.
- Two starts that take the same used-up range at the same moment: the ledger lets one win. I did not test what the other one tells him.
- Faults D05, D10, P01, P06, P07, P09 and P20 of the read have no test of their own; the brief left them out.
- The policy file's description names neither the rule for short runs nor the used-up range.
- All children, datasets, texts and databases in these tests are made up. No pipeline step, training, GPU job or real text ran.
- **Nothing here measures hit rate.** TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

TFM can now follow a failed or used-up search with the next one within a full run, up to three failed windows in a row, predict from the newest draws, and stay switched on beside hand runs without one run spoiling the other.
