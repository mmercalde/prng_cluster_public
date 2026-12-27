# s897a: random control pools, Beta X-RANDOM-CONTROL R1: Q1, Q2, Q3 closed

Base: `1238a39d5db6c6ab8c2480044326f48b0e9bce9f` (checked first; input sums OK). Proof and scratch folders: `/tmp/s897a_trees_aZTF` (removed). Python's own test folders are in `/tmp/pytest-of-michael`.

## Prior record
- Searches: `grep -rniEl "random.?control|control pool"` in the catalog, to-do list, backlog, leads, `docs/exchange`, `TB_RULING*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md` (hits listed, not all opened); `grep -rnil PDEATHSIG docs` (none); `PDEATHSIG|prctl|getppid` in all `*.py`.
- Q1, Q2, Q3, Q5 and the legend: ALREADY RECORDED (Beta's review; `READ_l231a.md` NIT 4). The specification: `CHAT_BETA_MESSAGES_20261224.md:1366-1404`. The kernel tie (`prctl`): NEW here. CHANGES A RULING: none.
- Reuse looked at: `play_once.py` and `proof_lane.py` kill children from a parent that still lives; that does not help when the parent was killed.
- Not searched: the host, ser8 archives, the private repository, project files outside the repository.

| Beta's point | Closed where | Test (red on the package, green now) | Left as a limit |
|---|---|---|---|
| Q1 unreadable folder ends the run | `run_practice_loop.py`, `random_control`: the second start is inside the protected call; the runner no longer looks into the folder | `..cannot_be_read_ends_no_run` [practice, off] | Any failed start is tried again, so a start that hangs costs 2 x 20 s, now also at a restart whose seed exists (before: 20 s) |
| Q2 late seal by a program left behind | `random_control.py`, `end_with`: the kernel kills it when its runner ends; it leaves at once if the runner is gone already | `..left_behind_by_its_runner..` [gives up, succeeds]; `..starter_is_gone_already..` | See the window below. Linux only |
| Q3a foreign partner | `import_practice.py`, `no_pair`: hash, target, arm, experiment, and `beside_record_sha256` = TFM's graded line | `..needs_the_seal_that_stands_beside..` | Hashes are compared, not computed anew |
| Q3b coverage lost | `import_practice.py`, `random_control`; `app.js` | `..coverage_stands_without_a_control` | - |
| Q3c one torn seal blanks all | the same: the pair is left out, with its reason (11 of 300, 12 and 12) | `..torn_seal_costs_its_own_pair` | A differing count of numbers now also costs only its own pair |
| Legend | `app.js:216`: the words are turned round, so "(orange)" stands beside the hit | `..page_says_what_is_left_out..` | - |

**Window left at Q2.** The killed runner's claim is free a moment before the kernel ends the control program: over 200 kills the program's last write came at most 0.016 ms after, and it was gone after at most 6.4 ms. A new runner needs 0.56 s for its own start alone, before it can reveal anything. A write already inside the kernel is finished, not a further one; a stalled disk was not measured. TFM waits for no lock (`measure_window.py`, `logs/window_q2.log`).

**Tests changed.** The console's made-up data got the partner, arm and target. The retry test now fails the first start at the program call, since the retry moved into the helper; its expectation is the same.

**Proof** (new tree, one file at a time, highest memory 0.64 GB): practice control 28, console control 10, o2_practice 21, map 13, attribution 17, o2_serve 88, o2_view 65 (2 skipped: no Chrome), streams 33, item 54 74 in four parts: 349 passed, none red. TFM's files with the control on, off and failing: the package's own test is green. Planted faults: 5 of 5 caught (`logs/planted_faults.log`). On the package 9 of the new tests are red (`logs/red_on_package_*`).
Fixed paths: only made-up temporary folders, or names inside the temporary tree. The trees held a `.git` pointer to this worktree, for reading, because the tests' own setup needs a checkout; that setup makes its own throwaway clone under the test folder.

**For the launcher (l232a), `app.js`, lines after this package:** 216 (legend), 3867-3868 (the first two branches), 3873-3876 (coverage, left out). Nothing else changed in that file.

**Q5, apart: `three_hangs_s897a.diff`**, on top of `package_s897a.diff`, 14 program lines net: three hangs in a row of one action end its tries in this run, with one line naming the action and the first draw left out. Its test is red without it; the file is 29 green with it. It changes the expected lines of the failing-control test (six hang lines become three and the closing line). For the advisor to decide.

What TFM can do now: a practice run goes on whatever state the control's folder is in, no control is sealed by a program left behind, and the console compares only true pairs. Nothing here measures hit rate. Next: Beta's second look, then the owner's landing.

BETA R1: Q1 closed yes, Q2 closed yes, Q3 a/b/c closed yes; 84 program lines (37 removed); window left at Q2: at most 0.016 ms after the claim is free (200 kills), a restart needs 560 ms; tests 349 green, red: none; package sum 3d7339c8083e
