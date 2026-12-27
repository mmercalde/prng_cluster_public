# s901a: random control pools, a short read of the three fixes

## Prior record
- Searches: `grep -niE 'random.?control|control pool|PDEATHSIG'` in the catalog, `TODO_CONSOLIDATED`, `BACKLOG`, `LEADS`; the same with `-rl` in `docs/exchange`, `TB_RULING*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md` (hits listed; opened: Beta's R1 and `CHAT_BETA_MESSAGES_20261224.md:1366-1404`, the specification).
- Q1, Q2, Q3: ALREADY RECORDED (Beta X-RANDOM-CONTROL R1). GAP 1 and the NITs: NEW, except that a grade delay is not a lost control (Beta R1, Q4: ALREADY RECORDED). CHANGES A RULING: none.
- Not searched: the host, ser8 archives, the private repository, `logs/` (owner rulings), the draft folders.

HEAD `b749211`. Input sums OK. Package `3d7339c8083e` applies; the delta takes back out of it cleanly. All runs used made-up files. Program lines below are those after the package.

## Findings
**GAP 1 (Q1). Two states of the control's folder still end the practice run.** Beta's own case (mode 000) is closed. But the runner looks through the whole workspace at its start and in every learner (`run_practice_loop.py:59-70`, called at `:338`), and the control's folder lies in it.
- A link in the folder's place, also a dangling one: `REFUSED aliased path`, exit 2.
- A folder with files that can be listed but not entered (mode 400): `REFUSED [Errno 13]`, exit 2.

TFM's files were not touched. With the link taken away, the same run went on and finished. The program makes neither state by itself; it takes a hand or a repair tool. The rule is older than the package and holds for every file there, but the READY's "a practice run goes on whatever state the control's folder is in" is not true. Change: `proposed.diff`, 2 + 2 program lines: the look-through passes over this one folder, and the control program itself refuses links. Tried: the four stopped cases now release all 3 draws. **My advice:** it need not hold the landing; correct the sentence or take the change.

**NIT 1. The page names a wrong cause.** If the folder is gone or closed after a good start, it says "it has no master seed, its start failed" (`import_practice.py:370-371`). In `proposed.diff`.

**NIT 2. "no draw has both yet"** (`app.js:3872`) also stands there when every pair was left out, where both grades exist. In `proposed.diff`.

**NIT 3. "Random control not recorded for: ..."** (`import_practice.py:422`, `app.js:3877`) also names draws whose control is sealed but not graded yet, and names left-out draws a second time. Smallest change: say "no counted random control for". Not in the diff.

## What held
| Asked | Result |
|---|---|
| Q1, other states | File in its place, mode 000 or 500 in mid-run, folder gone before a seal or between seal and grade, write error in the middle of a seal: exit 0, 3 of 3 draws released, 9 TFM lines, no foreign line among them. After the write error the next draw was sealed and paired again. |
| Q1, seed | Made before the first seal in a good start; a second start keeps it (package's test). A folder lost in mid-run gets no new seed: no control for the rest of that run. |
| Q2, thread | `random_control` is called only by the runner's `run` and `advance`, in its main thread. WATCHER imports only `receivers`. The call waits for the program, so a calling thread cannot end earlier. |
| Q2, ways to start | Plain, `nohup`, a user service, process 1 of its own namespace; from the main thread and from a helper thread: the control lived each time. |
| Q3, true pairs | Real lines of the runner through the importer: every draw paired. TFM seals a draw again (before or after the control), a grade line twice, a corrected grade on either side: no pair lost. Abstained pool: no pair, by design. |
| Q3, one limit | The partner is TFM's first line on the current dataset. If the first line stood on another dataset for the same draw, the pair would be left out, with its reason. I found no way to that in a practice run (by reading). |
| Q3, false pairs | Every foreign partner was left out. |
| Q3, coverage | From TFM alone, also with no folder. A draw before the first sealed one is not counted (by reading, `:400-401`). |
| Q4, real draws | No way found: the runner demands a practice marker, the program checks again (`random_control.py:130`), and the delta changes neither. The package's test is green. |
| Q5, tests | None weaker. The retry test fails the start one level lower and expects the same calls; the console's data only gained fields. |

## Runs and limits
- Package: practice control 28 passed; console control 7 passed, **3 skipped (no `node` here)**, so the page's wording was read, not run; streams, the 2 changed tests passed. With `proposed.diff`: practice control 27 of 28 run and passed (not the retry test), console control 7 and the same 3 skipped, item 54's link tests 3 passed.
- Not run: the rest of item 54 and streams, map, attribution, o2 files (green in the READY).
- The full disk was a file size limit on the control program alone. A disk that is really full also stops TFM's own writes. A stalled disk was not tried.
- One test process at a time, highest memory 0.63 GB, none killed. The test files hold no path to a real file, except names inside the made-up folders; two comments in a helper file name old notes. Nothing was blocked. The tree held a copy of this worktree's `.git` pointer, for reading. Temporary trees removed. Probes: `probes/`; sums: `results.txt`.

Q1 stands at "no" below only because of GAP 1.

CONTROL POOLS, READ: BREAK 0, GAP 1, NIT 3; Q1 closed no, Q2 closed yes, Q3 closed yes; a good control can be killed no; a true pair can be lost no; can land yes
