# READY l204a: every finished practice cycle explains its own model, in fewer lines

Base: `53f2404354a358b7b78569401072b2d4d0920838`, with `package_i26_land.diff`, `package_join_land.diff` and `package_i27_land.diff` applied first, in that order.
Proof and scratch folders: none left (`/tmp/l204a_*`, removed).

This replaces `READY_l200a.md`. `package_l204a.diff` is the whole package, with the b140 line in it.

**One choice for the advisor:** land the package as it is (159 program lines), or with `cut18.diff` on top (136). The cut gives up LL-8's comparison of hits with misses, and the check of the rebuilt votes against the sealed pools. I recommend the package without the cut: that comparison is the only part of the report that uses the grades.

## Prior record

**Searches** (this worktree, `grep -rlE 'LL-8|attribution_cycle|loop_attribution'`, files hit): `docs/PROJECT_FILE_CATALOG.md` 0, `docs/TB_RULING_*` (requests included) 0, `docs/PROPOSAL_*` 0, `docs/CHAPTER_*` 0, `docs/*_AUDIT.md` 0, `docs/BACKLOG.md` 0, `docs/TODO_CONSOLIDATED.md` 1, `docs/LEADS.md` 1, `docs/exchange/` 26, `docs/drafts/` 130. I read matching lines in the to-do list and in LEADS. The other hits were only counted.

| Item | Label | Where |
|---|---|---|
| LL-7 and LL-8 are on main and only watch | ALREADY RECORDED | `docs/TODO_CONSOLIDATED.md:230` |
| The report in the loop, only watching (way B) | ALREADY RECORDED: the owner, 2026-12-25, 6:20 PM, as quoted in the brief | the brief |
| The hole in the test (GAP 1), NIT 1, NIT 2, NIT 3 | ALREADY RECORDED | `READ_l202a.md` |
| The smaller program, the repaired test, `cut18.diff` | NEW | this package |
| Changes a ruling | none | |

**Not searched:** the owner's ruling files (`logs/`, not in git), the hosts, SER8, the private repository, item 16's package.

## What TFM can do now that it could not do before

| What | Where | Test |
|---|---|---|
| Every finished practice cycle starts a separate program that explains its model with LL-8, unchanged | `agents/watcher_loop.py:2001`, `:2018` | `tests/test_loop_attribution.py`, run "on" |
| Each cycle keeps its own record in `loop_runs/<cycle>/attribution/`: every survivor's seed, rank and signed share of each feature, and the model's checkpoint sum | `scripts/diagnostics/loop_attribution.py:104`, `:126` | the same test, `check_records`; `probe_truth.py` |
| The record is about the ranking that was really sealed: a report whose rebuilt votes or ranking differ from the sealed pool is refused | `loop_attribution.py:72`, `:80` | the equal case only, in both; I did not plant a difference |
| A report that fails or is too slow is one log line, and the loop goes on | `agents/watcher_loop.py:2018` | the same test, runs "fails" and "too slow" |

## What changed since l200a

**Point 1, lines out.** The package goes from 180 to 159 added program lines: 132 in the program, 22 in the loop, 5 in the settings.
- The five you named: the report's own seconds and memory, their two imports, `started`.
- The reading of named options. The program now takes the cycle folder and the seconds as two plain arguments.
- The separate exits for "abstained" and "already has its record". An abstained cycle now ends at the check at `:39`. A second start now does the work and then fails when the record is moved into place; the first record stays untouched (`probe_fault3_and_late.out`).
- The sum check of four input files before the work. LL-8 itself checks the scored rows and the model. The dataset keeps its check (`:50`). The sidecar has no check of its own any more; the ranking must still equal the sealed one.
- In `record.json`: the counts, the rule's text (now in the program's first lines) and the copy of the sealed reference (it is in `cycle.json`). The two lists of files read are one list, `inputs`.
- In the loop: the call sits in `_terminal` behind the reason "sealed", which only `_complete` gives. `_complete` is now unchanged, which should make the merge with item 16 easier.

Kept on purpose: the time limit inside the program (it ends a report whose loop was killed), and the removal of LL-8's temporary folders.

**Point 2, `cut18.diff`,** on top of the package. It takes out the graded draws, the rebuilt votes and their check; LL-8 gets an empty list of draws. The test's line on graded draws goes with it. The program is then 109 lines, 136 in all. What stays: seed, rank, shares, the model's sum, and the check of the ranking against the sealed order.

**Point 3, GAP 1.** The test now compares `watcher_policies.json` too, without its `loop_attribution` section (`tests/test_loop_attribution.py:125-127`). l202a's fault 3 (the report changes a retrain limit) is now red, and the file named is `watcher_policies.json`.

**Point 4, NIT 2.** One condition (`loop_attribution.py:55`). A report started by hand for the first cycle, after later draws were graded, ended well with 0 graded draws, the same as its first record.

## The setting

`watcher_policies.json:219`, `loop_attribution`: `mode` is `practice` (as shipped) or `off`; `timeout_seconds` is 120.

- **What forbids "on":** nothing in practice.
- **Which run turns it on:** the first practice workspace set up from a commit that holds this package.
- **Real draws:** it cannot start. The first line of `_explain` returns when there is no practice request, before the setting is read, and `start()` refuses such a request in a workspace without the practice marker. Turning it on there would need a code change.

## What I ran

One at a time, two threads. No file went over 3 GB and none was killed.

| Test | Result | Time | Peak |
|---|---|---|---|
| `tests/test_loop_attribution.py`, package | 1 passed | 41 s | 635 MB |
| `tests/test_loop_attribution.py`, with `cut18.diff` | 1 passed | 41 s | 635 MB |
| `tests/test_b140_loop_staged_name.py` | 38 passed | 3 s | 98 MB |
| `tests/test_retrain_swap.py -k recipe` | 4 passed | 2 s | 162 MB |
| `probe_truth.py` (l202a's, unchanged) | 1 passed; largest share difference 0.000000003; model sums and first 20 ranks equal in three cycles | 16 s | 571 MB |
| `probe_fault3_and_late.py` | 2 passed: fault 3 red; late start; second start | 41 s | 603 MB |

The attribution test plays three made-up draws four times: on, off, failing, too slow. Pools (numbers and seeds) and grades (draw, state, hit or miss) are equal as exact bytes. Decisions, step commands and all other files are equal after times, ids, checksums and process numbers are blanked. The report's own files are left out.

**Fixed paths:** a search for `/home/michael` finds nothing in the attribution, b140, retrain-swap and item 54 tests; `tests/test_watcher_loop_lane_a.py` (imported, not run) has it in comments only. The `daily3` names sit under temporary folders: b140 at `:69`, item 54's helpers under `tmp_path` (`:29-30`), lane A under `WL_SELFTEST_DIR` (`:51`), which I set to a temporary folder.

**The diffs:** each one, applied to its own base, gives the same bytes as the tree I tested.

## What I did not run

- `tests/test_practice_loop_item54.py` and `tests/test_watcher_loop_lane_a.py` as files. l200a reports both green, but the place of the call in the loop has changed since, so they belong in the landing proof.
- `probe_truth.py` with `cut18.diff`: it prints the number of graded draws, which that version does not record.
- The rest of the landing proof, any training, a tree model, a graphics card, the real Step 6, a cycle that abstained.

## Limits

- The package is still above the estimated 85 lines: 159, or 136 with the cut.
- NIT 1: change `mode` only when no retrain request waits; any edit of the settings file closes a waiting request (`POLICY_CHANGED`).
- NIT 3: all reports of a workspace share one work folder; if a killed loop's report still runs when the next one starts, one of the two can lose its record.
- A cycle whose report was cut off is not explained later.
- The loop waits for the report, so a STOP can be noticed up to 120 seconds later.
- The order check allows rounding differences of 0.00001 of the largest score; the sealed order is the one recorded.
- Until the package is committed, the new program must be copied into a trial workspace by hand.
- Item 16 also changes `agents/watcher_loop.py`; I have not seen its package.
- Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## Files

`package_l204a.diff`, `cut18.diff`, `delta_since_l200a.diff` (from l200a with its b140 line), `probe_truth.py` and `.out`, `probe_fault3_and_late.py` and `.out`, the four test logs, `SHA256SUMS`. The worktree holds the three stack packages and this package, without the cut. Nothing was staged or committed.
